# KV cache demotion in uzu

Implementation plan for the working tree at `9574dd825`. Paths below are relative to `crates/uzu-engine/src/` unless they start with `crates/`. All new names and rollout thresholds are proposals.

## 1. Decision and success criteria

Use **two virtual sparse code stores with identical logical token indices** on Metal, sharing one set of scales. Write new K/V in the existing INT8 format. Between streams, that is between user turns and between the steps of a tool loop, when the KV budget requires it, convert eligible full pages of old tokens to packed INT4 and unmap their INT8 pages. Keep every token addressable through attention. Do not change the rendered history, context limit, position counters, RoPE, or recurrent state.

This is a **memory feature**. Prior measurements (stage 0) showed no speedup on M1 Max, so do not plan for one. The hypothesis is that a compressed history costs less memory without hurting later turns and tool steps, unlike eviction, which lengthened the next answers. Evaluate complete tasks, including conversion, subsequent prefill and decode.

Adopt the mixed-format softmax reduction and the page lifecycle from [Minima-KV](https://arxiv.org/abs/2608.23834). Adapt its FP8/TQ3 stores to uzu's rotated INT8 representation and a symmetric INT4 codec. Choose tokens by class and age instead of attention scoring. The paper reports quality and direct-decode speed from separate profiles, so validate the exact shipping configuration for both.

Initial scope is opt-in, single-owner, causal full attention on Metal with sparse buffers and head dimension up to 256. Start with text-only Qwen hybrid models (Qwen3.5-9B, Qwen3.8-27B). Leave Gated DeltaNet and other recurrent layers untouched. **Include target-model speculative decoding**: both checkpoints ship with a speculator. Draft caches stay INT8. Indexer-selected attention (Qwen4) was added later, see the last part of section 6. Exclude ring/sliding-window caches, multimodal inputs, relative-logit variants and head dimension 512 until independently qualified. No promotion, automatic eviction, K4V2 tier, context extension or changes to exported model configuration.

## 2. Architecture and invariants

### Geometry

Sparse pages are **256 KiB** and heaps are 256 pages, 64 MiB (`backends/metal/context.rs`). For four KV heads of dimension 256, as in both target models:

| Buffer (each of K and V) | Bytes per token | Tokens per 256 KiB page | Tokens per 64 KiB page |
|---|---:|---:|---:|
| INT8 codes | 1,024 | 256 | 64 |
| INT4 codes | 512 | 512 | 128 |
| BF16 scales | 8 | 32,768 | 8,192 |

The demotion unit is one INT4 page, 512 tokens here. It releases two INT8 pages and maps one INT4 page per code buffer. Smaller or misaligned units can release nothing on balance.

### Logical addressing

Each participating `AttentionState` owns its INT8 code buffers, its scales and optional INT4 code buffers. The INT4 buffers have the same token capacity, including the suffix reserve, and are created on first demotion. Physical memory is mapped only for pages the store needs.

| Logical tokens | Policy | INT8 codes | INT4 codes | Scales |
|---|---|---|---|---|
| [0, 512) | Protected | Mapped | Hole | Mapped |
| [512, 1536) | Demoted | Hole | Mapped | Mapped |
| [1536, 2048) | Protected or recent | Mapped | Hole | Mapped |
| [2048, 2304) | Active suffix if needed | Mapped | Hole | Mapped |

Token 512 keeps index 512 in either store. Never compact the INT4 ranges toward zero. The CPU supplies lists of logical tiles to each dispatch. There is no shader lookup from logical to physical heap pages.

- Within one owner, every visible committed row has exactly one authoritative code format. Both copies may exist during conversion. No reader sees a partially converted page.
- Owners are independent. A row's format in one layer does not affect another layer, so layers may temporarily or permanently have different placements.
- All append, scratch suffix and acceptance writes target mapped INT8 rows. The mutable last page stays INT8. Never demote rejected candidates, speculative scratch, padding or merely sampled tokens without committed KV.
- Every eligible key appears exactly once across all splits for a given query. Keep the original absolute key positions. Storage holes must never be loaded, even by masked, aligned or prefetched vector loads.
- Keep `KVCacheState::context_length`, `prefix_len`, `rope_position`, accepted IDs, sampling state and the logical token budget unchanged.
- Once a page is INT4, all future readers of that state must support it. Never disable the mixed path on a live state with holes. Stop future conversions or rebuild from canonical history if compatibility changes.

### Codec: shared scales

`kv_quantize_row` stores `scale = bf16(absmax / 127)`, so the largest code in an ordinary nonzero row is exactly ±127. The row maximum is therefore already encoded in the INT8 scale, and INT4 needs no scale of its own:

- Convert codes only: `q4 = rint(q8 * 7 / 127)`, in [-7, 7]. No code lands on a rounding tie. Zero rows stay zero.
- Read `q4` with the existing scale and the constant factor `127 / 7`.

Since scales are never moved, INT4 needs no second scale store and no scale page sharing or rollback. This is a deliberate codec choice. It differs from recomputing a BF16 `absmax / 7` scale in about 0.4% of code values, so confirm quality with this exact codec.

### Policy

Class plus age, driven by a KV budget:

1. Demote only when the forecast of the target model's KV for the next prefill exceeds the high-water budget. Stop below the low-water mark or when no eligible page remains. Short sessions never convert. The marks cover target KV only.
2. Order: past reasoning, then old tool results, then old assistant answers. Oldest first within a class. Completed turns go first, then completed steps of the current turn in the same class order.
3. System and user messages, the incoming suffix and a guard of recent tokens stay INT8. **The current turn is not protected as a whole**: inside a tool loop, finished reasoning, tool results and assistant text older than the guard are eligible at the next step. A step is one stream, closed successfully. Tool results are never treated as user messages, even if the template renders them in a user frame.
4. Form pages from the union of the classes admitted so far. Isolated reasoning spans lose their edges to alignment, while adjacent eligible classes join into long runs.

Simulated net saving as a share of the ideal, for reasoning-only demotion with varied span lengths and about 400 protected tokens between spans:

| Mean reasoning span | 256 KiB pages | 64 KiB pages |
|---:|---:|---:|
| 500 tokens | 11% | 74% |
| 1,000 | 48% | 87% |
| 2,000 | 74% | 94% |
| 4,000 | 87% | 97% |

At 256 KiB, a span of exactly 500 tokens saves nothing. Page size is therefore a design decision for stage 2, not a detail.

The policy cannot help when protected text dominates. Nothing is converted while a stream is generating, so a single very long generation can still exceed the budget until the next stream starts.

### Proposed data model

| Component | Responsibility |
|---|---|
| `DemotionPolicy` | Runtime opt-in, class order, recent-token guard, high and low budget marks |
| Token classes | Sorted token intervals per message class, kept next to `LanguageModelState` |
| `KVCache` | Existing INT8 buffers and scales, plus optional INT4 K and V code buffers |
| `KVPlacement` | Per owner: sorted INT4 tile ranges and the immutable GPU tile lists built from them |

Keep the policy outside the kernels. Shared-KV consumers read the owner's `AttentionState` through `MaybeMut::Const` and so see its placement automatically, but qualify their attention variants before enabling them. Scratch-only KV allocations stay single-format.

## 3. Implementation sequence

### Stage 0 — Close the remaining quality questions

Earlier scratch-prototype results, INT4 on both K and V compared with INT8. Not reproducible from this checkout; record the patch and model revisions if they are cited further.

| Question | Result |
|---|---|
| Teacher-forced KL, 9B and 27B | At most 0.0016 |
| 27B free generation, INT4 on every write, 85 turns | Answers +5.8% longer (95% CI +1.1 to +11.7), 80 vs 81 correct |
| 27B demotion of old rows, 15 long-reasoning dialogues | Length -8.1% (CI -16.6 to +1.9), 15 vs 13 correct |
| K4V2 for the oldest rows, 27B | Length +15.1% (CI +2.8 to +30.3), looks harmful |
| Speed on M1 Max | Neutral in the 9B at 16K, about 5% slower in the attention microbenchmark at 128K |

Samples are small. Still open, in this order:

1. Verify that the second turn actually reuses prior reasoning in the baseline for each target model and template. Do the same for each step of a tool loop: a template may keep reasoning within the current turn and drop it after the next user request. Record prefix hits, resets and accepted token intervals.
2. Emulate the shared-scale codec and compare it with the codec used above.
3. Run dependent multi-turn tasks at 32K and 100K+ context: code edits, debugging with tools, reuse of earlier calculations, remote recall. Compare INT8, class-ordered INT4 and age-ordered INT4 at equal bytes. Record correctness, answer length, cap hits and total tokens per task.
4. Evaluate long tool loops within one turn separately. The demotion result above covers completed turns only. INT4 on every write did compress the current turn, but with histories up to 4.5K tokens. Here the model keeps working from its own compressed reasoning over a long loop. Compare demotion inside the loop with demotion of completed turns only, and tune the recent guard on this case. Record repeated tool calls and steps to completion.
5. If K4V4 hurts, test a larger recent guard or K8V4 and recompute the memory model.

**Exit:** a policy and codec within the agreed quality budget, and measured page coverage on real dialogues.

### Stage 1 — Token classes, planner and control path

- Add a pure Rust planner near `encodable_block/mixer/attention/state.rs`. Input is class intervals, protected spans, committed length, recent guard, unit size and bytes to free. Take the union of admitted classes, subtract protected spans, align starts up and ends down to the unit, remove already converted units and coalesce. For example, with 512-token units [300, 2100) yields [512, 2048). Repeated planning must be idempotent.
- In `crates/legacy/nagare/src/chat/token.rs`, pass class intervals with `StreamInput` through the instance bridge. **Count raw sampled tokens, not parser tokens**: `crates/legacy/hanashi/src/chat/hanashi/token.rs` collapses several sampled tokens into one framing marker and drops some special tokens from the parser view. Carry raw token intervals through framing and across `try_append`. Take the class from message provenance, not from the rendered role. Verify them against `LanguageModelState::tokens()`. Account for prompt-supplied opening markers and delayed final-token acceptance. Treat ambiguous spans as protected.
- **Run conversion at the start of the next stream**, after `prepare_input` has confirmed prefix reuse and before `prefill` calls `prepare`. This covers both a new user request and a tool continuation, and `try_append` accepts both. A dropped template, an edited history or an ended session then costs no wasted conversion. If the template drops historical reasoning, the following re-prefill rebuilds the cache in INT8. Report the feature as effective only within tool loops for that template. Do not change templates to force a hit.
- Require that the previous stream closed successfully. `LanguageModelStream::close` drains pending GPU work, but `Drop` discards its errors, and a prefix hit alone does not prove completion. Otherwise skip conversion or rebuild.
- Forecast memory from what `prefill` will really map, `new_context_length + max_batch_length` rows, plus INT4 destinations, draft cache growth, leases still pending release and whole-heap growth. Conversion time counts toward the TTFT of the next turn or tool step. Convert down to the low-water mark in one go, so that a long loop does not pay for a small conversion at every step.
- Add a disabled-by-default runtime option and report why a request is ineligible.
- Clear placement on `state_reset`, session replacement and full re-prefill. For rollback into an INT4 page, invalidate the state and rebuild before writing. Reject unsupported fork, snapshot and rewind paths up front.

**Exit:** dry-run logs show precise eligible ranges and forecast savings, with zero changes to generation or allocations with the feature off.

### Stage 2 — Sparse unmapping

Touch `backends/common/buffer/sparse.rs`, `backends/metal/buffer/sparse.rs` and `backends/metal/heaps.rs`.

1. Leave INT8 `map(until)` and `AttentionState::prepare` unchanged. `map` skips everything below its high-water `length`, so holes are never refilled **as long as retirement does not lower `length`**. Assert that no write targets a retired row.
2. Add `unmap(range)` for INT8 code buffers and `map_range(range)` for INT4 code buffers, both page-aligned. Keep unsupported backends and the `!` implementation compiling.
3. Key heap leases by virtual page range. Add a consuming split to `MetalHeapPage`, so retiring the middle of an extent neither frees neighbours nor double-frees. Make `Drop` unmap live extents only.
4. Choose the page size. `MetalHeaps` already takes it as a parameter, but the context has one instance and buffers read `context.heaps`. Benchmark a 64 KiB pool for participating code buffers against 256 KiB: page coverage, mapping calls, TLB effect on attention, heap reuse. Sparse page size is fixed at buffer creation, so select the pool when the session is created, use it for both code formats and store it in each sparse buffer. For page size P and B4 INT4 bytes per 32-key tile, an owner's unit is `32 * P / gcd(P, B4)` tokens. Disable the feature for an owner whose unit is too large to be useful.
5. Unmap only after the conversion and all earlier readers have completed. Both `map_range` and `unmap` set `did_ops` under the sparse-state lock, so the next submission waits for the sparse queue. Release leases after the unmap event, as `Drop` already does. That release is asynchronous, so count pending leases against headroom and drain them when needed before the next batch or prefill.
6. Sparse buffers are not retained by command buffers (`backends/metal/buffer/mod.rs` retains only global dense buffers). Either extend retention to sparse resources and leases, or add a cancellation-safe completion guard around conversion and attention.

**Exit:** tests map A/B/C, unmap B, read A/C, append D without remapping B, reuse freed leases and destroy the state with operations in flight. Check physical counters after completion, including fault injection.

### Stage 3 — Conversion

- Extend `backends/common/kernel/kv_layout.rs` with packed byte sizing. An INT4 byte offset is the INT8 offset divided by two in both RowMajor and MxuTiled. Pack consecutive code bytes as two signed nibbles, even byte low.
- Because scales do not change, conversion is a **flat elementwise pass over a contiguous byte range**. It needs no row, head or layout logic. One kernel covers both layouts, with a specialization that subtracts `V_CODE_BIAS` from V. Implement a scalar Rust reference first, then the Metal kernel following the registration pattern of `kv_cache_update.metal`.

**Protocol, per owner and bounded batch**

1. Map the INT4 destination for K and V. On failure, release it and stop demoting. The INT8 source is untouched.
2. Encode K and V conversion, build the candidate placement with its tile lists, and wait for successful completion. On a recoverable failure here, unmap the new destinations once outstanding GPU work has finished.
3. Publish the new placement for this owner under `&mut` state access. K and V switch together.
4. Unmap the INT8 pages and retire their leases. Keep failed retirements and retry them.

Batches from several layers may share a command buffer. Size them by the available headroom. After a failure, owners already converted stay valid. Treat an invalid GPU state as a session error requiring rebuild. Keep this path behind a test gate until all mixed readers are ready.

### Stage 4 — Mixed attention using the existing reduction

Do vector, matrix SIMD and prefill first, then MXU. Do not enable session-level conversion until every read path of a device family is ready, because a decode-only prototype cannot process a new user message.

1. **Tile lists instead of run descriptors.** Give each format's dispatch a list of logical 32-key tile indices and split that list uniformly. The kernels already iterate through `VisibleKeyBlocks::block_at`, so the change is an indirection there. A list for 256K tokens is at most 32 KiB. A split may cross holes, so fragmentation adds no output slots.
   - INT4 uses an explicit list. INT8 uses an explicit list up to the last INT4 run, then an arithmetic contiguous tail. Lists are immutable per placement, so appending tokens uploads nothing and never mutates a list that queued work still reads.
   - Express split bounds, causal clipping and the MXU mask-free prefix in list coordinates. With n4 demoted tiles, the INT8 total, causal cutoff and fully visible prefix are each the original count minus n4, and a tail entry maps to tile `list_index + n4`. A tile holding both prefix and suffix stays on the masked path.
   - `matrix_simd.h` calls `block_at(chunk_block)` before checking the split end. Move the check first, or the list read goes out of bounds.
2. **Splits.** Compute the total split count with the existing policy for the full key length, raise it to at least two, then divide it between formats by tile count, at least one each and at most one per tile. The policy may have returned one split because only one fits its 256 MiB prefill scratch budget, so check scratch explicitly for two. If two do not fit, shrink the prefill chunk or reject the geometry before any demotion.
3. **Output slots.** Put INT8 in slots [0, n8) and INT4 in [n8, n8 + n4). The combine kernel ignores slot order. Bind disjoint subranges of the partial buffers with dispatch-local split indices. Do not add an output-base argument to the shaders.
4. **INT4 specialization.** INT4 rows lie strictly inside the committed prefix of a causal cache, so every query sees all of them, including speculative trie nodes. Build one configuration per kernel family and geometry: split output, no trie, no mask. The INT8 dispatch keeps the trie and mask variants.
5. **Loads and scale factor.** Unpack nibbles into registers in the existing load helpers and restore the V bias where the arithmetic expects it. Sparse attention reads both formats in one dispatch instead, because every query picks its own keys: a bitmap of INT4 tiles decides the format per key, and the factor `127 / 7` goes into the K and V scales of the INT4 keys. Fold the K factor `127 / 7` into the query score scale. Apply the V factor **once to the finished numerator** when storing the partial. On MXU the V scale is part of the log score, the quantized probabilities and the denominator correction, so do not put the factor into only one of them.
6. Pass the optional INT4 view and placement alongside `AttentionInput` in `backends/common/kernel/attention.rs`. For mixed inputs force split output, then run one `AttentionMatrixCombine`. Keep the unmodified direct and split routes when no INT4 pages exist.
7. Preserve the invariant of `matrix_combine.metal`: a partition returns a base-2 normalization reference m, denominator l and unnormalized rotated numerator u, both relative to `exp2(m)`. On MXU, m includes the log V scale and, because of lazy rescaling, can be below the true maximum. This is valid because l and u share the reference, so tests must not require m to equal the maximum. An empty partition writes a zero sum and finite zero numerator. Sinks, inverse rotation and gate are applied once by the existing finalization.

**Exit:** both kernel families handle alternating units, long runs, suffix-only queries, tries and multi-token prefill. First compare list execution over INT8 only with the old path, then mixed execution with a reference using the exact stored values. Distinguish codec error from attention implementation error.

### Stage 5 — Session integration and rollout

- Connect stages 1–4 under a single opt-in flag. Enable only for configurations with every required read path qualified. While disabled, add no GPU dispatches, tile lists or INT4 allocations, and do not compile the INT4 specializations.
- Verify the full sequence: first prefill, generation, accepted turn, prefix reuse, demotion, prefill, decode and reset. Include cancelled turns, empty reasoning, partial markers, two tool calls in a turn, a long tool loop that crosses the budget several times, a new user request after such a loop, edited history and a new session reusing the same heap.
- Verify speculative decoding with demoted history: trie masks, rejection, acceptance compaction and final acceptance. Compaction only moves rows at or above the committed prefix. Never assume target and draft token coordinates match.
- Provide a global kill switch for new sessions. Existing mixed sessions keep their mixed readers until reset. Report requested versus effective policy and fallback reasons.

## 4. Validation and release gates

### Correctness and resource tests

| Area | Tests | Required evidence |
|---|---|---|
| Placement | Random spans, classes, completed and current turns, tool results in user frames, guards, unit edges, repeated calls, budget marks, resets | Exact disjoint cover and no protected or mutable rows converted |
| Token intervals | Markers split across sampled tokens, dropped special tokens, continuation | Intervals match `LanguageModelState::tokens()` |
| Codec | All 256 INT8 codes, zero rows, V bias, nibble order, both layouts | Packed bytes match the scalar reference |
| Sparse memory | Fragmented heaps, repeated append, cancellation, partial allocation failures, failures between mapping and publication, abandoned GPU work and drop | No hole reads, premature reuse, remapped history or leaks |
| Attention | INT8-only lists, INT4 history, alternating units, GQA, sinks, gate, tries, long prefill, masked INT8 splits, list end within a SIMD chunk, MXU scale handling | Compare with reconstructed dense reference using per-dtype tolerances established on INT8 controls |
| Session | Identical prompt replay, continuation, edits, rollback, failed close, concurrent independent sessions | Same logical IDs and positions, no unexpected re-prefill, isolated ownership |
| Disabled mode | CPU, Vulkan and Metal build checks where supported, original tests and greedy fixtures | Existing outputs and dispatch paths preserved |

Extend `crates/uzu-engine/unit/encodable_block/kv_cache_state_test.rs` and the attention tests under `crates/uzu-engine/unit/backends/common/kernel/attention/`. Add Metal-specific mapping and event tests and end-to-end chat tests in the existing session suite. Run focused tests first, then the CI equivalent, `cargo +nightly nextest run --profile=ci --workspace`, and `cargo check -p uzu-engine --no-default-features --features cpu` for the CPU build. Record unavailable hardware and untested paths explicitly.

### Memory and speed

For 16 full-attention layers (Qwen3.8-27B), four KV heads and dimension 256, KV takes 33,024 bytes per token in INT8. Demotion removes 16,384 of them, leaving 16,640. At 262,144 tokens and 80% actual demotion this saves 3.2 GiB, about 40% of KV, before page rounding and temporary allocations. Qwen3.5-9B has eight such layers, so all of its figures are half.

Freed pages return to the `MetalHeaps` pool. A heap is released to the system only when all of its pages are free. With the former 64 MiB heaps device memory did not drop at all after demotion, so heaps are now 4 MiB (see section 6). The recorded peak is monotonic. Measure separately:

- mapped KV bytes by owner, pages free in retained heaps, and process residency;
- new heap allocations and peak memory when the same conversation **continues to grow** after demotion, against an INT8 control.

Extend `attention_bench.rs` and `attention_prepare_bench.rs`. The current attention benchmark covers 1K and 8K prefixes, so add 16K to 256K where supported, with 0%, 25%, 50% and 80% compressed coverage, contiguous and fragmented. Cover SIMD and MXU devices, single-token decode, speculative batches and prefill chunks. MXU has not been measured at all. Record:

- Pending retirements, peak conversion overlap, scratch, actual page coverage and heap reuse after reset.
- CPU planning time, mapping and queue waits, conversion bandwidth, dispatch count, partial reduction cost, TTFT including conversion, decode latency and whole-task wall time.
- Paired task success, reasoning tokens per follow-up, completion length, repeated tool calls, context-limit hits, accepted draft tokens per pass and p50/p95 latency. Hold device, prompts, seeds, sampler, template and thermal conditions fixed. Repeat runs and report uncertainty.

**Proposed release gates** to agree before running the final evaluation:

1. All correctness, stress and lifecycle tests pass. No extra maps or dispatches on the disabled path. Investigate any repeatable disabled-path slowdown above 1%.
2. At 80% actual coverage, mapped target KV bytes fall at least 35% versus INT8 for the example geometry. Peak memory after continued growth is lower than the INT8 control. Peak during conversion fits the configured headroom.
3. On dependent multi-turn tasks and, separately, on long tool loops, target at most 1 percentage point loss in success, at most 5% more reasoning tokens and no more than 5% p95 end-to-end slowdown versus INT8. Report paired confidence intervals and inspect individual recall failures. Insufficient evidence keeps the option experimental.
4. Publish quality and speed from the same kernel and policy settings. Compare against eviction on the same tasks. A memory-only win may justify an opt-in mode on memory-constrained devices.

## 5. Suggested change sets

1. Token intervals, class policy, placement planner and dry-run accounting. In parallel, the remaining stage 0 checks.
2. Sparse `unmap` and `map_range`, lease splitting, resource lifetime, page size decision, memory counters and stress tests.
3. Tile lists in vector and matrix SIMD attention over INT8 only, with no format change. This isolates the riskiest shader change.
4. Packed INT4 sizing, conversion kernel, INT4 specializations and mixed reduction with synthetic pages.
5. MXU tile lists and INT4 loads.
6. Gated session integration, follow-up prefill, speculative decoding, reset and failure recovery.
7. Hardware and multi-turn evaluation, decision on defaults and separately gated extensions.

Each change set must keep ordinary INT8 execution usable. Do not publish a mixed placement to a live session before the reader, allocator and recovery gates pass together.

## 6. Implementation status and results (2026-12-28)

Implemented on branch `kv-cache-demotion-int4`. Opt in with `UZU_KV_DEMOTION=<high MiB>[:<low MiB>[:<recent tokens>]]`; the defaults are low = 3/4 of high and 2048 recent tokens. Numbers are from one M1 Max unless they name the M5 Max.

### Memory

Qwen3.5-9B, 80% of the prefix demoted, `demotion_shrinks_device_memory`. "Device" is what Metal holds for the cache.

| Prefix | Mapped KV | Device, 64 MiB heaps | Device, 4 MiB heaps | After 8K more tokens, INT4 / INT8 mapped |
|---:|---:|---:|---:|---:|
| 16,384 | 260 to 160 MiB | 320 to 320 MiB | 260 to 172 MiB | 288 / 388 MiB |
| 49,152 | 776 to 472 MiB | 832 to 832 MiB | 776 to 488 MiB | 600 / 904 MiB |

Conversion of about 200 MiB takes 21 to 29 ms.

### Speed

Median GPU time of a whole target pass, INT4 against INT8, `demoted_cache_matches_int8_on_a_model`. Passes of 512 rows are too noisy to rank (differences from -5% to +7%).

| Model, prefix | INT4 share | 1 row | 8 rows |
|---|---:|---:|---:|
| 9B, 16K | 41% / 78% | +1.3% / +2.1% | +1.5% / +1.6% |
| 9B, 64K | 40% / 80% | +1.3% / +3.4% | +1.6% / +2.7% |
| 27B, 16K | 41% / 78% | -1.4% / -1.4% | +1.2% / +2.0% |

- Without INT4 rows the results are bit-identical to INT8.
- Decode passes give INT8 the usual splits and INT4 three times as many (`policy::format_splits`). Sharing the splits by tiles made passes of 8 rows up to 107% slower in the attention microbenchmark (`mixed_attention_timing`). The factor was picked on M1 Max only.
- In the chat, passes on turns with INT4 history took about 4% longer, with run-to-run spread of the same size.

### Quality

- 9B and 27B, median KL against INT8 at most 6.4e-4. Mean KL on 9B at 16K reaches 0.05 because of single rows. An INT8 control that differs only in prefill chunks also has such rows, but smaller ones (largest KL 1.1 against 7.6).
- 20 dependent dialogues of 4 turns, 9B, greedy, up to 8K tokens, everything eligible demoted (`kv_demotion.rs`): 76 of 80 correct with INT4, 77 of 80 without. Of the misses, INT4 has two calls of a tool instead of an answer and one misread number, which also spoils the next turn; INT8 has three tool calls. Follow-up answers are 1.1% longer (95% CI -3.6% to +7.6%). Accepted draft tokens per pass: -0.7% (CI -2.2% to +0.8%).

### Not covered

- The `webgpu` build (no slang library here). Qwen4 as a whole model on MXU: the kernels pass their tests on M5 Max, but the model was not run there.
- Dialogues above 8K tokens, long tool loops inside one turn, and class order against age order. The release gates on quality are therefore still open.
- Known and left alone: demotion waits with `futures::executor::block_on`, which panics inside another `futures` executor (Tokio is fine).

### Замеры на других Mac

`scripts/bench-kv-demotion.py` повторяет замеры памяти, скорости и качества и печатает таблицы; отчёт и сырые данные остаются в `target/kv-demotion/`. Проверка длинных циклов с инструментами — тест `long_tool_loops` в `crates/legacy/uzu/tests/kv_demotion.rs`: модель сама проходит цепочку из 48 накладных (около 20K токенов), ведёт сумму и в конце отвечает на вопрос о самых старых накладных, которого заранее не знает.

#### M5 Max (40 ядер GPU, 128 ГБ), Qwen3.5-9B, 2026-12-28

До появления ядер MXU, читающих INT4: оба формата на SIMD-ядрах, около 80% кэша в INT4:

| Замер | INT8 | INT4 | Изменение | INT8 на MXU | INT4 против MXU |
|---|---:|---:|---:|---:|---:|
| KV на 32K, МиБ | 516 | 312 | −39,5% | | |
| Проход 1 токена, 16K, мс | 10,62 | 10,69 | +0,6% | 10,10 | +5,9% |
| Проход 8 токенов, 16K, мс | 12,52 | 12,56 | +0,3% | 11,01 | +14,0% |
| Проход 512 токенов, 16K, мс | 220,9 | 221,4 | +0,2% | 108,4 | +104% |
| Проход 1 токена, 64K, мс | 12,42 | 12,36 | −0,5% | 11,51 | +7,4% |
| Проход 8 токенов, 64K, мс | 16,64 | 16,51 | −0,8% | 12,59 | +31,2% |
| Проход 512 токенов, 64K, мс | 458,4 | 460,2 | +0,4% | 142,0 | +224% |

- Циклы на 48 вызовов (8 задач, 20K токенов): 8/8 в обоих форматах, старые накладные 16/16, лишних вызовов нет.
- Диалоги (40 по 4 вопроса): 149/160 в INT4 и 151/160 в INT8; только INT8 прав в 7 вопросах, только INT4 — в 5. Диалогов хотя бы с одной ошибкой 5 и 4.

Вывод: формат на M5 почти бесплатен, но отказ от MXU ради него — нет. Для M5 нужны ядра MXU, читающие INT4.

#### Ядра MXU с чтением INT4, M5 Max, 2026-12-28

Как устроено:

- Раскладка MXU хранит коды группами по 16 байт, а INT4 сохраняет номера кодов. Байт хранит два кода, отстоящих на 4, поэтому 8 байт разворачиваются в 16 операндов INT8 сдвигом и маской. Развёрнутый код в 16 раз больше кода INT4, это исправляет множитель `127 / (7 * 16)` в масштабах запроса и значения. Смещение значений остаётся 128.
- Матричный блок умеет умножать INT8 на INT4 сам, но не принимает INT4 из регистров.
- Обычное число частей делится между форматами по плиткам. Утроение частей INT4, как на SIMD, было хуже: до +28% вместо +5…7% в худшем случае.

GPU-время прохода Qwen3.5-9B, около 80% кэша в INT4, против INT8 на MXU:

| Токенов в проходе | 16K | 64K |
|---:|---:|---:|
| 1 | −1,4% | −5,8% |
| 8 | −0,7% | −5,1% |
| 512 | +1,6% | +4,2% |

Один слой attention: −4…−46% на 1 и 8 токенах, −23…+7% на 16, около +12,5% на 512. Из них примерно 6% даёт разделение на два прохода со списком плиток, ещё 6% — то, что операнды проходят через регистры; сама распаковка около 0,6%. Проверено и отброшено: загрузка 16 байт сразу на два фрагмента (медленнее), отдельное ядро INT8 без масок (около 1 п.п.), чтение номеров плиток раз за шаг (1,3 п.п.), прямой адрес для сплошных отрезков (без эффекта).

Память KV на 32K: 516 → 312 МиБ. Диалоги (30 по 4 вопроса): верно 114/120 в INT4 и 112/120 в INT8.

Циклы на 48 вызовов (40 задач, 20K токенов): целиком верно 38/40 в INT4 и 39/40 в INT8. Старые накладные: 79/80 и 80/80, одно число INT4 вспомнил неверно. Лишних вызовов нет. Токенов INT4 написал на 9,6% больше (95%: +0,9…+21,7), в основном из-за нескольких задач, где модель начала подробно пересчитывать сумму.

Контроль: те же 40 задач с другой нарезкой промпта (куски по 200, 130 и 70 токенов), то есть с другим округлением, по три повтора на INT8 и на INT4.

| Прогон | INT8: верно | INT4: верно | INT8: токены | INT4: токены |
|---|---:|---:|---:|---:|
| Исходная нарезка | 39/40 | 38/40 | | +9,6% |
| Куски 200 | 36/40 | 37/40 | −2,3% | −1,3% |
| Куски 130 | 37/40 | 37/40 | −1,3% | −1,4% |
| Куски 70 | 37/40 | 37/40 | −0,8% | −1,0% |
| Три повтора вместе | 110/120 | 111/120 | | +0,2% к INT8 (95%: −1,3…+1,7) |

Токены в строках прогонов даны против исходного INT8. Старые накладные в повторах вспомнены 240/240 в обоих форматах.

Прибавка 9,6% не повторилась. Её дали задачи 15 и 22, где модель начала подробно пересчитывать сумму. Таких срывов (длина больше 1,5 обычной) вышло 2 на 160 циклов INT4 и 0 на 160 циклов INT8: разница в пределах случайности, но редкое учащение эти числа не исключают.

##### Qwen3.8-27B-M, M5 Max, 2026-12-28

GPU-время прохода, около 80% кэша в INT4, против INT8 на MXU:

| Токенов в проходе | 16K | 64K |
|---:|---:|---:|
| 1 | −0,9% | −4,2% |
| 8 | −0,2% | −3,0% |
| 512 | +1,7% | +4,2% |

Память KV на 32K: 1032 → 624 МиБ. Предсказания следующего токена расходятся с INT8 примерно как у INT8 с другим округлением, на 64K чуть сильнее (средний KL до 1,8e-3 против 7,5e-4 у контроля на 16K).

| Проверка | INT8 | INT4 |
|---|---:|---:|
| Диалоги (70 по 4 вопроса) | 278/280 | 278/280 |
| Циклы на 48 вызовов | 24/24 | 24/24 |
| Старые накладные в циклах | 48/48 | 48/48 |
| Токены в циклах | | +0,1% (−0,9…+1,2) |

У каждого формата ошибся один диалог. INT4 в диалоге 29 дал ответ, который получается, если взять из старого отчёта число на две строки выше нужного (302 вместо 377). С исходной нарезкой это повторяется, с тремя другими нарезками ответ верен. Вместе с одним неверным числом у 9B (97 вместо 66) это две ошибки чтения старых данных в INT4 и ни одной такой в INT8: слишком мало для вывода, но при включении по умолчанию за этим стоит следить.

##### Qwen4-35B-A3B-M, M1 Max, 2026-12-29 (эмуляция)

До появления ядер разреженного внимания сжатие на Qwen4 не работало: из 40 слоёв внимание есть в 10, все десять разреженные (блоки по 4 токена, до 2048 токенов на запрос), и `demotion_tile_keys` их исключал. Движок отвечал `Unsupported`.

Качество проверено эмуляцией в отдельной копии: старые коды округляются до уровней INT4 и остаются в INT8. На Qwen3.5-9B (16K) медианный KL эмуляции совпал с настоящим INT4: 8,5e-5 против 8,4e-5 при 41% и 8,0e-6 против 8,9e-6 при 78%.

| Проверка | INT8 | INT4 (эмуляция) |
|---|---:|---:|
| Диалоги (20 по 4 вопроса) | 80/80 | 80/80 |
| Циклы на 48 вызовов | 12/12 | 12/12 |
| Старые накладные в циклах | 24/24 | 24/24 |
| Токены в циклах | | +2,0% (−7,2…+11,1) |

Следующий токен на 16K: расхождение INT4 с INT8 такое же, как у INT8 с другим округлением. На 64K при 80% INT4 медианный KL 1,8e-4, контроля с другим округлением там нет.

KV занимает около 10 КиБ на токен: 645 МиБ на 64K. При 80% INT4 экономия по расчёту около 250 МиБ на 64K и 1 ГиБ на 256K при весах 29 ГиБ.

Попутно: Qwen4 на INT8 недетерминирован. Два одинаковых кэша дают средний KL до 4e-3, повтор жадной генерации меняет длину ответов. У 9B оба кэша совпадают точно. Причина не искалась.

##### Qwen4-35B-A3B-M, M1 Max, 2026-12-29 (настоящий INT4)

Разреженное внимание читает оба формата за один проход: формат ключа берётся из битовой карты тайлов (`KVPlacement::int4_bits`), множитель `127 / 7` входит в масштабы K и V. Пока контекст короче бюджета индексатора, работают прежние смешанные ядра плотного внимания.

GPU-время прохода, около 80% кэша в INT4, против INT8:

| Токенов в проходе | 16K (75% INT4) | 64K (80% INT4) |
|---:|---:|---:|
| 1 | +0,1% | +0,5% |
| 8 | +0,5% | +0,2% |
| 512 | +1,0% | +3,8% |

Два одинаковых кэша INT8 расходятся до 1,3%, на 512 токенов сделано всего 5 замеров. Отдельно внимание медленнее на 5–12%, но в проходе модели его доля мала.

Память KV: 720 → 465 МиБ (−35%) на 64K с добавленными при замерах токенами и 325 → 200 МиБ (−38%) на 32K. Metal после роста кэша ещё на 8K токенов держит 395 МиБ вместо 503.

| Проверка | INT8 | INT4 |
|---|---:|---:|
| Диалоги (20 по 4 вопроса) | 80/80 | 80/80 |
| Циклы на 48 вызовов | 12/12 | 12/12 |
| Старые накладные в циклах | 24/24 | 24/24 |
| Токены в продолжениях диалогов | | −0,6% (−2,7…+0,8) |
| Токены в циклах | | −3,2% (−14,3…+8,4) |

INT8 здесь взят из прогона эмуляции: его ядра не менялись. Медианный KL к INT8 на 16K 6,0e-4 (38% INT4) и 4,0e-6 (75%), на 64K 1,4e-4 (80%), как в эмуляции.

MXU, M5 Max: все тесты движка проходят, в том числе `sparse_mixed_attention_matches_int8`. GPU-время одного слоя разреженного внимания с 80% INT4 против INT8 (два прогона, случайные блоки):

| Токенов в проходе | 16K | 64K |
|---:|---:|---:|
| 1 | +17…18% | +14…17% |
| 8 | +11…20% | −1…+2% |
| 16 | +15…16% | −3% |
| 512 | −1,5% | −35% |

На одном токене это около 2,5 мкс на слой, то есть около 25 мкс на проход из десяти таких слоёв. Сама модель на M5 не запускалась: Qwen4 там не скачан.
