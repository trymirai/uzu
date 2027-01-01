# Formal model of the engine's load-bearing arithmetic

Lean 4 proofs about the parts of `uzu-engine` where a mistake is silent: cache compaction, allocator size classes,
weight relayout, PRNG counters, sampling filters, dispatch partitioning and the roofline bounds of the matmul kernels.
It does not model whole kernels, floating point rounding or the Metal memory model.

| Module | Engine code | What is proved |
| --- | --- | --- |
| `PrefillPlan` | `stream.rs::plan_ngram_prefill_chunks` | chunks sum to the prompt, each is in `1..=max_batch`, the loop ends |
| `Gumbel` | `sampling/gumbel.rs::revidx`, `unified_sampling.metal` | no two logits share a PRNG word |
| `InterleavedRows` | `layout/interleaved_rows.rs` and its kernel | the in-place relayout is a bijection |
| `ContextRing` | `context_ring_update.metal` | the batched update equals the one-by-one CPU update, without write races |
| `Tlsf` | `allocator/block/allocator.rs::free_list_index` | a block from a higher class always fits |
| `KvAccept` | `attention/state.rs::KVCacheState::accept` | compaction keeps every accepted row, also in a full ring |
| `Partition` | `gemm/selection.rs`, `gemm/policy.rs` | any tuned split target gives a correct partition |
| `Sampling` | `bridge/helpers.rs`, `unified_sampling.metal` | valid filters always accept a token; the old narrowing could make them invalid, the present one cannot |
| `Roofline` | `gemm/policy.rs` | lower bounds on weight traffic and time, and which tile height is fastest |

```bash
lake build                            # checks every proof, a few seconds, no dependencies
lake env lean Audit.lean              # fails on `sorry`, `native_decide` or a non-standard axiom
lake exe vectors > vectors.txt        # golden vectors, computed by the definitions the theorems are about
```

The tests called `*_matches_formal_model` in `crates/uzu-engine/unit` run the engine's own functions on `vectors.txt`.
They tie the model to the code: when a function changes, its test fails until the model and the proof follow.

`Roofline` is used with `cargo bench -p uzu-engine --lib -- Metal/Kernel/Roofline`, which prints the weight bytes and
the chosen kernel of each case.

[PLAN.md](PLAN.md) describes the way from here to theorems about the generated code.
