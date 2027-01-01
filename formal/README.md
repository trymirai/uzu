# Formal model of the engine's load-bearing arithmetic

Lean 4 proofs about the parts of `uzu-engine` where a mistake is silent: cache compaction, allocator size classes,
weight relayout, PRNG counters, sampling filters, dispatch partitioning and the roofline bounds of the matmul kernels.
It does not model floating point rounding. Two kernels are proved as the Metal compiler emits them, see below.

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

```bash
lake build                            # checks every proof, a few seconds, no dependencies
lake env lean Audit.lean              # fails on `sorry`, `native_decide` or a non-standard axiom
lake exe vectors > vectors.txt        # golden vectors, computed by the definitions the theorems are about
lake exe aircheck < vectors.txt       # runs the compiled kernels in Lean on those vectors, about two minutes
```

The tests called `*_matches_formal_model` in `crates/uzu-engine/unit` run the engine's own functions on `vectors.txt`.
They tie the model to the code: when a function changes, its test fails until the model and the proof follow.

`Roofline` is used with `cargo bench -p uzu-engine --lib -- Metal/Kernel/Roofline`, which prints the weight bytes and
the chosen kernel of each case.

## Theorems about compiled Metal

[`UzuAir/`](UzuAir) defines a part of AIR, the LLVM code inside a `.metallib`, and a threadgroup whose threads take
their steps in any order. The theorems are about the compiler's output, copied by `extract.py`.

| Proof | What is proved about the compiled kernel, for every size and every order of steps |
| --- | --- |
| `ContextRing` | `context_ring_update` never leaves its buffers and leaves the ring that the CPU version leaves |
| `InterleavedRows` | `prepare_interleaved_rows` moves every code of the only copy of the weights to its place, for 16, 48 and 96 row bytes |

```bash
python3 UzuAir/extract.py METAL_DIR --check   # the committed Lean is what the Metal compiler emits
```

`METAL_DIR` is `target/<profile>/build/uzu-engine/<hash>/out/metal`. The proofs trust the definition in `Ir.lean` and the
memory model in the header of `Group.lean`. They do not say that a kernel finishes.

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

```bash
cd engine
lake build                            # fetches Aeneas and Mathlib on the first run
lake env lean Audit.lean
./extract.sh --check                  # the committed Lean is what the current Rust translates to
```

`FunsExternal.lean` and `TypesExternal.lean` are written by hand: they say what a few standard-library types and functions do, and
are trusted together with Charon and Aeneas.

[PLAN.md](PLAN.md) describes the way from here to theorems about the generated code.
