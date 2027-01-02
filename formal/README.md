# Formal model of the engine's load-bearing arithmetic

Lean 4 proofs about the parts of `uzu-engine` where a mistake is silent: cache compaction, allocator size classes,
weight relayout, PRNG counters, sampling filters, dispatch partitioning and the roofline bounds of the matmul kernels.
It does not model floating point rounding. Twelve kernels are proved as the Metal compiler emits them, and for 525 more
it is proved where they write, see below.

| Module | Engine code | What is proved |
| --- | --- | --- |
| `PrefillPlan` | `stream.rs::plan_ngram_prefill_chunks` | chunks sum to the prompt, each is in `1..=max_batch`, the loop ends |
| `Gumbel` | `sampling/gumbel.rs::revidx`, `unified_sampling.metal` | no two logits share a PRNG word |
| `InterleavedRows` | `layout/interleaved_rows.rs` and its kernel | the in-place relayout is a bijection |
| `ContextRing` | `context_ring_update.metal` and its CPU version | the batched update equals the one-by-one CPU update, without write races |
| `Tlsf` | `allocator/block/state.rs::free_list_index` | a block from a higher class always fits |
| `Allocator` | `allocator/block/state.rs::State` | every operation keeps the regions of a buffer apart and the free lists consistent |
| `KvAccept` | `attention/state.rs::KVCacheState::accept` | compaction keeps every accepted row, also in a full ring |
| `Partition` | `gemm/selection.rs`, `gemm/policy.rs` | any tuned split target gives a correct partition |
| `Sampling` | `bridge/sampling_limits.rs`, `unified_sampling.metal` | valid filters always accept a token; the old narrowing could make them invalid, the present one cannot |
| `Speculation` | `trie/accepted_rows.rs` | whatever the drafts were, the output is the one of plain decoding |
| `Roofline` | `gemm/policy.rs` | lower bounds on weight traffic and time, which tile height is fastest, and when more splits stop paying off |
| `Hazards` | `backends/metal/hazards.rs` | dispatches without a barrier between them never race, and the parts of a stacked projection get none |

## Check everything

Needs an Apple silicon Mac with Xcode, the engine's Rust toolchain, and [elan](https://github.com/leanprover/elan)
(`brew install elan-init`), which picks the right Lean version by itself.

```bash
formal/check.sh
```

It checks the proofs, that the golden files are current, that the Lean kernels are what the Metal compiler emits here,
and that the engine and the GPU agree with the model. It stops at the first failure. The slowest parts are the release
build and `aircheck`. The same steps one by one:

```bash
lake build                            # checks every proof, a few seconds, no dependencies
lake env lean Audit.lean              # fails on `sorry`, `native_decide` or a non-standard axiom
lake exe vectors > vectors.txt        # golden vectors, computed by the definitions the theorems are about
lake exe airvectors > air_vectors.txt # what the compiled kernels do in Lean, for the GPU to repeat
lake exe aircheck < vectors.txt       # runs the compiled kernels in Lean on those vectors, about two minutes
```

The committed kernels come from Xcode 27.0 (Metal compiler 32023.921). Another version may emit other code for the same
source. Then `extract.py --check` differs, which is not a mistake in the kernel: run `extract.py` without `--check` and
see whether the proofs still pass.

After a change in the engine, regenerate the file that no longer fits (`extract.py`, `vectors`, `airvectors` or
`extract.sh`) and repair the proof. A proof that still passes needs nothing.

To compare the speed of a branch with its fork point, on the Mac fleet:

```bash
scripts/benchmarks/merge_bench.sh origin/main
```

That needs `PREFECT_API_URL` and `PREFECT_API_AUTH_STRING`. With `-h local -m MODEL -d DATASET` after `origin/main` it
measures on this Mac and needs neither.

The tests called `*_matches_formal_model` in `crates/uzu-engine/unit` run the engine's own functions on `vectors.txt`,
and those called `*_matches_air_model` run its kernels on the GPU with the inputs in `air_vectors.txt`.
They tie the model to the code: when a function changes, its test fails until the model and the proof follow.

`Roofline` is used with `cargo bench -p uzu-engine --lib -- Metal/Kernel/Roofline`, which prints the weight bytes and
the chosen kernel of each case.

## Theorems about compiled Metal

[`UzuAir/`](UzuAir) defines a part of AIR, the LLVM code inside a `.metallib`, and a threadgroup whose threads take
their steps in any order. The theorems are about the compiler's output, copied by `extract.py`.

| Proof | What is proved about the compiled kernel, for every size and every order of steps |
| --- | --- |
| `ContextRing` | `context_ring_update` leaves the ring that the CPU version leaves |
| `InterleavedRows` | `prepare_interleaved_rows` moves every code of the only copy of the weights to its place, for 16, 48 and 96 row bytes |
| `SplitKReduce` | `gemm_split_k_reduce` adds up any number of partial products, with any choice of scale, bias and soft cap. Not for the Hadamard transform |
| `DraftBlocks` | `prepare_draft_blocks` gives every draft token its ancestors, with and without a tree |
| `Elementwise` | `tensor_add_bias`, `tensor_add_scale`, `gated_residual_expand` and `gather_vocabulary_logits` compute their formula |
| `Tokens` | `map_token_ids`, `logit_transform`, `pooling_mean` and `short_conv_pack` compute their formula |

Each proof also says that the kernel never leaves a buffer, has no data race and changes nothing but its output. Kernels
that come in several number formats are proved for `float`. The result of a floating-point operation is a fixed but
unknown function of its inputs: the theorems say which numbers are added and multiplied in which order of the compiled
code, and nothing about rounding. The assumptions of each theorem are the sizes the engine has to pass.

```bash
python3 UzuAir/extract.py METAL_DIR --check   # the committed Lean is what the Metal compiler emits
```

`METAL_DIR` is `target/<profile>/build/uzu-engine/<hash>/out/metal`. The proofs trust the definition in `Ir.lean` and the
memory model in the header of `Group.lean`. They do not say that a kernel finishes.

### Where kernels write

The parts of a stacked projection run at the same time, each writing its own columns of one output. That is only right if
no kernel writes outside its columns. [`UzuAir/Footprint`](UzuAir/Footprint) proves it for every compiled kernel that
computes or rotates a matrix product: `Gemm`, `GemmTrellis`, `GemmTrellisDecode`, `GemmTailBitingDecode`,
`GemmTrellisReduce`, `Gemv`, `GemvMxuTiled` and `ActivationTransform`. `GemmSplitKReduce` is proved as a whole above.

```bash
python3 UzuAir/Footprint/footprint.py METAL_DIR   # finds a certificate for every write, about a minute on 32 cores
lake build Certificates                           # Lean checks them
```

1. `reader.py` takes every write to the output from the compiled kernel: how its address is computed, and under which
   conditions it happens. What it does not understand becomes an unknown value, which can only make the proof harder.
2. `search.py` looks for a certificate: the steps that lead from the sizes to the bounds of the row and the column.
3. `Check.lean` checks a certificate, and `Sound.lean` proves that a checked one is right. The search is not trusted.

`Certificates.inside` is the result: for every size, every thread and every number of loop rounds, a write stays in one
row, between the first and the last column. `recorded` adds that its bytes are among those that the barriers see. The
certificates are about the kernels built here, so they are generated and not committed.

`Family.Promise` in `Promises.lean` lists what the theorem assumes about a dispatch, such as the number of threadgroups,
and that an output has at most 2<sup>20</sup> rows and columns and 2<sup>31</sup> elements. These were read from the Rust
code, which is not proved to keep them. Trusted are also `reader.py` and the passes of Apple's `metal-opt` that it uses to
inline functions and unroll loops. Nothing is proved here about the values written, about reads, or about the scratch
buffers of a split product.

## Theorems about the compiled Rust

[`engine/`](engine) goes one step further: [Charon and Aeneas](https://github.com/AeneasVerif/aeneas) translate the
engine's own Rust to Lean, and the theorems are about that translation. A mistake in reading the source is no longer
possible there.

| Proof | What is proved about the translated function |
| --- | --- |
| `PrefillPlan` | `plan_ngram_prefill_chunks` ends, never panics and equals the model |
| `Tlsf` | `free_list_index` equals the model for every size from 8 bytes up |
| `Allocator` | after any sequence of calls that return, live blocks never overlap and stay inside their buffer |
| `DispatchPlan` | `select_split_k` always splits `K` into equal parts of whole blocks, for any tile and target the policy picks |
| `SplitK` | `largest_even_split` gives every part the same number of whole steps |
| `Sampling` | the `u32` the GPU reads from `top_k` and `suffix_repetition_length` always satisfies what the sampler needs |
| `Speculation` | `accepted_rows` ends, never panics, and keeps exactly the tokens plain decoding would give |
| `Weights` | `has_affine_kernels` accepts exactly the formats that have a compiled kernel |
| `KvAccept` | `KVCacheState::{new, accept, ring_params}` never panic on valid input and equal the model |
| `KvSequence` | after any sequence of batches the cache holds the accepted history, with and without a ring |

`formal/check.sh --rust` checks these too. Besides elan it needs `charon` and `aeneas` in `PATH`: unpack
`aeneas-macos-aarch64.tar.gz` of an [Aeneas release](https://github.com/AeneasVerif/aeneas/releases) whose name ends in
`f06cd91`, the revision in `engine/lakefile.toml`. Charon uses the Rust toolchain `nightly-2026-11-25` with the
components in the archive's `rust-toolchain`; rustup fetches it.

```bash
cd engine
lake exe cache get                    # once: compiled Mathlib, otherwise the next step takes hours
lake build                            # fetches Aeneas on the first run
lake env lean Audit.lean
./extract.sh --check                  # the committed Lean is what the current Rust translates to
```

`FunsExternal.lean` and `TypesExternal.lean` are written by hand: they say what a few standard-library types and functions do, and
are trusted together with Charon and Aeneas.

[PLAN.md](PLAN.md) describes the way from here to theorems about the generated code.
