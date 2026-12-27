# MongrelKV v1/v2 Sparse KV & Hybrid Recurrent-State Hydration for `uzu`

## Motivation

`uzu` runs high-throughput local LLM inference with Walsh-Hadamard + INT8 quantized KV caches, sliding-window attention (SWA) ring buffers, Gated DeltaNet (`DeltaNet`) recurrent mixers, and DFlash/DFlare speculative decoding.

This PR integrates the open-standard **MongrelKV** binary memory-page specification (`MKKV` v1/v2 sparse global-only & multi-scope KV pages, `MHSP` v1/v2 Qwen4 GDN + QSA hybrid recurrent-state pages, and fail-closed `CHSP` handling) directly into `uzu-engine` and the OpenAI-compatible `cli` server, consuming the canonical `mongrelkv` Rust crate with **zero duplicated wire codec logic**.

> **Dependency note:** For local development and conformance verification, root `Cargo.toml` references `mongrelkv = { path = "../mongrelkv/rust" }`. Before merging upstream, switch this dependency entry to `mongrelkv = { git = "https://github.com/VisorCraft/MongrelKV" }` (or the published crates.io release).

## Architecture

### 1. Backend-Agnostic Passthrough KV Hydration (`crates/uzu-engine/src/mongrelkv.rs`)
- Decodes `MKKV` v1 (`bf16`, `int8_g32`, `int4_g32` two's-complement `[-8, 7]`) and `MKKV` v2 per-layer mixed precision (e.g. `l23q8_restq4`) via the canonical `mongrelkv` crate.
- Applies FP64-accumulated RoPE position rebasing (`delta_pos = pos_offset - captured_token_origin`) supporting `Gemma4Proportional`, `NeoX`, `Norm`, and per-layer `RoPE::inverse_frequencies_cpu`. Enforces `spec/MKKV-v2.md` §6 by unconditionally rejecting `delta_pos != 0` on local/sliding-window layers (`!page_layer.is_global || ring_capacity().is_some()`), YaRN/LongRoPE attention scaling (`rope.scale != 1.0`), and non-sequential RoPE axes.
- Hydrates dequantized FP32 K/V directly into `AttentionState::kv` via a backend-agnostic passthrough `AttentionPrepareKernel` (`RoPEKind::None`, `has_queries = false`, `append_kv = true`, `norm_params = None`, mapping `pos_offset + n_tokens` with `suffix_length = 0` and chunking uploads by `ATTENTION_SUFFIX_CAPACITY = 4096` so 8K/16K/32K+ pages hydrate cleanly without panicking).

### 2. Exact Empty-SWA Semantics (`attention/state.rs`, `attention/rope.rs`, `attention/mod.rs`)
- Adds a zero-cost `unpopulated_prefix_len: u32` field (default `0`) to `KVCacheState`.
- Under `SwaUnpopulatedPolicy::CompactSkip` (default), unpopulated sliding-window layers on sparse global-only `MKKV` pages (`fa_5_11_17_23`) keep `context_length == 0` and `prefix_len() == 0` — eliminating both recycled-buffer leakage and phantom `exp(0) = 1` softmax denominator dilution — while `sequential_rope_position()` and `rope_position()` advance by `n_tokens` so continuation queries receive exact RoPE and log-scaling positions.
- When hydrating at `pos_offset > 0` with unpopulated SWA layers: if `n_tokens >= ring_capacity`, all pre-window SWA tokens are strictly expired and cleared (`prefix_len() == 0`, `sequential_rope_position() == pos_offset + n_tokens`); partial-window gaps (`n_tokens < ring_capacity`) fail closed so continuation tokens can never attend to expired pre-window entries.
- Multimodal image `Sequential` RoPE behavior is preserved bit-for-bit (`unpopulated_prefix_len == 0` on all standard requests).
- `SwaUnpopulatedPolicy::Reject` fails closed if any owned attention layer is unpopulated.

### 3. Hybrid Recurrent-State Support (`MHSP` v1/v2 & `CHSP` Fail-Closed)
- **`MHSP` v1/v2 (`DeltaNet` + QSA `Attention`):** Decodes FP32 (`v1`) and disk-quantized `Int8Group32` / `Bf16` (`v2`, restored once to FP32). Transposes GDN `conv_state` from canonical wire layout `[dconv - 1, conv_dim]` to `uzu-engine`'s `[conv_dim, dconv - 1]`, uploads FP32 `[NV, DV, DK]` `ssm_state`, marks `DeltaNetState` hydrated (`is_empty = false`) only in Phase 2c after backend completion, and hydrates QSA attention KV via the passthrough prepare kernel. Fails closed with `MongrelKVError::UnsupportedArchitecture` if an `MHSP` page carries subsystems `uzu-engine` does not hydrate (QSA indexer rings, stateful PLE causal conv, or MTP next-n states) or if `pos_offset != 0`.
- **`CHSP` v1/v2 (Cascade 3 Mamba-2 hybrid):** Strictly validates wire format and cryptographic security first, then fails closed with `MongrelKVError::UnsupportedArchitecture` because `uzu-engine` does not implement a Mamba-2 SSM mixer.

### 4. Two-Phase Atomicity & Speculative Decoding Safety
- Hydration stages and validates all security checks, layer schedules (rejecting looped schedules, KV-sharing targets, stateful output convs/n-gram stream ops), `page_layer.is_global == is_model_global`, geometry, `pos_offset == context_length`, and finite tensor payloads in CPU memory before mutating any live `AttentionState`, `DeltaNetState`, or `TransformerState`. State cursors (`context_length`, `unpopulated_prefix_len`, `DeltaNetState::is_empty = false`) are updated only after `wait_until_completed().await?`.
- On `LanguageModelState::mark_mongrelkv_hydrated`, `speculator_state` is cleared (`None`) and all DFlash/DFlare speculator sites in `LanguageModelStream` safely skip speculation when `speculator_state.is_none()`, preventing stale draft hidden-state drift or speculative rollback corruption of hydrated prefix slots.

### 5. Security, CLI/Server Plumbing & Prefix-Cache Isolation (`spec/SECURITY.md`)
- **Disabled by default (zero overhead):** No filesystem access occurs unless `--enable-mongrel-kv-dir <DIR>` is configured on `cli server` (and passing any `--mongrel-kv-*` policy flag without `--enable-mongrel-kv-dir` fails closed at startup).
- **Confined TOCTOU-free loading & pre-HTTP-200 validation:** `handle_chat_completions` verifies `page_path` and sidecars via `mongrelkv::read_confined_file` (`openat` dirfd traversal with `O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC`) and `mongrelkv::parse_manifest_json` (rejecting unknown fields and duplicate JSON keys), enforces `pos_offset == 0`, binds `system_prompt_sha256` directly to the canonical effective `system`/`developer` text extracted from `request.messages` (failing closed on malformed/non-text/non-leading system messages), rejects explicit thinking/reasoning controls and forces thinking disabled (failing closed on `ThinkingSupport::AlwaysOn`), rejects multimodal attachments, and runs lock-free read-only model/geometry/context pre-flight validation (`LanguageModel::validate_verified_mongrelkv`) — returning OpenAI-formatted **HTTP 400** before committing HTTP 200 on any failure.
- **Provenance & integrity flags:** `--mongrel-kv-require-manifest`, `--mongrel-kv-require-checksum`, `--mongrel-kv-system-prompt-sha256`, `--mongrel-kv-base-fingerprint` (64-hex `vo_basis_sha256` or existing `mindfall_base_fingerprint.json`, failing closed on missing path-like arguments), `--mongrel-kv-hmac-key-file` / `MONGREL_KV_HMAC_KEY_HEX` (plus `--mongrel-kv-hmac-key-hex`), and `--mongrel-kv-oscar-rv-folded`.
- **Cryptographic prefix-cache isolation:** `nagare::chat::token::Session` is the single source of truth for `active_isolation_salt` (`mongrelkv:<sha256>` vs `standard_prefix_cache_salt` via `escape_standard_cache_salt`). `active_isolation_salt()` returns `None` whenever `prefix_valid` is invalidated by a failed/cancelled turn, and both `stream()` reset-recovery and tokenizer reprefill automatically re-hydrate `hydrated_mongrelkv` (or fail closed) rather than silently running cold text-only.
- **Linux CPU-only buildability:** Promoted `vulkan` from an unconditional Linux target dependency in `crates/legacy/uzu/Cargo.toml` to a standard optional feature (`vulkan = ["uzu-engine/vulkan"]`, mirrored in `crates/legacy/cli/Cargo.toml`), matching `uzu-engine`'s existing feature design so `--no-default-features --features cpu` builds and tests cleanly on Linux hosts without `SLANG_DIR`/`VULKAN_SDK`.

## Verification Scope & Results

> **Runtime scope note:** All verification below was executed on a **Linux x86_64 CPU host** (`--no-default-features --features cpu`, no macOS Metal hardware or Vulkan/Slang SDK installed on host). Metal (`prepare.metal`), Vulkan (`prepare.slang`), and WebGPU kernel compatibility was verified by inspecting shader specialization preconditions for `RoPEKind::None && !has_queries && append_kv`, while end-to-end execution was verified on `uzu-engine`'s real `Cpu` backend (`AttentionPrepareKernel`, `AttentionKernel`, `DeltaNetConvUpdateKernel`, `DeltaNetUpdateKernel`, `Transformer<Cpu>`, and `cli` server handlers).

Commands executed on Linux x86_64:
- `RUSTUP_TOOLCHAIN=stable RUSTC_BOOTSTRAP=1 cargo test -p uzu-engine --no-default-features --features cpu -- mongrelkv`
  - **11/11 PASS** (Bolt `head_dim=512` `MKKV` v1 `bf16`/`int8_g32`/`int4_g32` & v2 `mixed_v2` CPU passthrough attention, exact empty-SWA zero-leak/zero-dilution/exact-RoPE, FP64 RoPE rebasing invariance, 2-layer `Transformer<Cpu>` sparse SWA+global atomic hydration & continuation forward pass, 2-layer hybrid `Transformer<Cpu>` `MHSP` v1/v2 `DeltaNet`+QSA hydration & continuation forward pass, `DeltaNet` conv transpose & CPU kernel equivalence, `CHSP` fail-closed `UnsupportedArchitecture`, `captured_token_origin` rebasing & SWA global-base guard, full POSIX symlink/`mkfifo`/allowlist/HMAC/provenance/salt-escape security suite, official `conformance/vectors.json` verification, and Round 2 regressions including `n_tokens = 4132 > 4096`, expired pre-window SWA ring clearing, `RopeStyle` inv-freq rebasing, NUL `tenant_id`, and hybrid `captured_token_origin == 0`).
- `RUSTUP_TOOLCHAIN=stable RUSTC_BOOTSTRAP=1 cargo test -p uzu-engine --no-default-features --features cpu -- encodable_block::mixer::attention::state`
  - **3/3 PASS** (`ring_accepts_append_then_wrap`, `ring_accept_over_capacity_keeps_last`, and multimodal image `rope_position_after_image`).
- `RUSTUP_TOOLCHAIN=stable RUSTC_BOOTSTRAP=1 cargo test -p nagare --no-default-features`
  - **26/26 PASS** (including `failed_mongrelkv_turn_invalidates_salt_and_rehydrates_on_retry`).
- `RUSTUP_TOOLCHAIN=stable RUSTC_BOOTSTRAP=1 cargo test -p cli --no-default-features --features cpu`
  - **97 passed, 0 failed** (1 pre-existing ignored), including all `mongrel_kv` HTTP 400, system-prompt binding, thinking rejection, startup CLI validation, prefix-cache isolation, and `CHSP` fail-closed tests.
- `RUSTUP_TOOLCHAIN=stable RUSTC_BOOTSTRAP=1 cargo clippy -p uzu-engine --lib --no-default-features --features cpu -- -D warnings`
  - **0 warnings**.
- `RUSTUP_TOOLCHAIN=stable RUSTC_BOOTSTRAP=1 cargo clippy -p uzu-engine -p cli -p uzu -p nagare -p shoji --all-targets --no-default-features --features cpu -- -D warnings -A clippy::manual_is_multiple_of`
  - **0 warnings** (`manual_is_multiple_of` suppressed solely for an untouched upstream test in `trellis_tail_biting_matmul_test.rs`).
- `RUSTUP_TOOLCHAIN=stable RUSTC_BOOTSTRAP=1 cargo fmt -p uzu-engine -p cli -p uzu -p nagare -p shoji --check` and `RUSTUP_TOOLCHAIN=stable RUSTC_BOOTSTRAP=1 ./scripts/check-rustfmt-discovery.sh`
  - Clean (all 625 Rust files under `crates/uzu-engine` discovered).
