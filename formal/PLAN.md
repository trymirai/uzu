# Plan: full Lean formalization of Uzu

Phase 1 modelled under 1% of the engine by hand. This plan describes how to get from there to theorems about the
engine's real code, in what order, and when to stop.

## 1. What "full" means

One top-level statement, for one backend (Metal) and one model architecture at first:

> For every model file the loader accepts and every prompt that fits the context, the engine finishes, stays inside its
> memory, and samples each token from the distribution that the architecture's definition gives, up to a stated
> numerical error. Speculative decoding does not change that distribution.

It splits into claims that are useful on their own:

| Claim | Says | Stage |
| --- | --- | --- |
| A. Host safety | No reachable engine state is invalid; every accepted config has a kernel | 1 |
| B. Kernel safety | No races, no access outside a buffer, every output written exactly once, for all sizes | 2 |
| C. Kernel meaning | Each kernel computes its tensor formula in exact arithmetic | 3 |
| D. Rounding | The distance between the real result and the exact one is bounded | 4 |
| E. Composition | Kernels and host code together implement the model and the sampler | 5 |
| F. Speed | The dispatch plan is the best one under a cost model that matches measurements | 6 |

**A claim counts only if it is about generated code.** The Lean definition must come from the Rust or Metal compiler's
output, not from a person reading the source. Hand-written models remain as specifications.

### What we trust

Every theorem rests on this list. Each stage must keep it current.

- Lean's kernel and its three standard axioms
- Rust: the compiler, and the Charon and Aeneas translation
- Metal: everything Apple does after AIR (the LLVM code inside a `.metallib`), the driver and the GPU
- Our Lean definition of AIR, which is tested against the GPU but not proved
- Apple's tensor operations on M5 and later, which we describe but cannot inspect

### Out of scope

Vulkan, WebGPU and the CPU backend, the legacy crates, tokenizers, downloads and Apple's compiler. The CPU backend holds
391 of the engine's 492 uses of `unsafe`. Miri or a bounded checker such as Kani suits it better than Lean.

## 2. What we know already

| Fact | Consequence |
| --- | --- |
| The release build has 818 Metal kernels in 71 families | Proofs must be per family and generated per variant |
| Two families, `matmul/gemm` and `matmul/gemv`, hold 495 of the 818 | They need shared lemmas; the other 69 families hold 323 |
| The compiled code uses 45 LLVM instructions and 90 distinct built-ins | A Lean definition of this subset is a bounded task |
| 220 kernels in 6 families call Apple's tensor operations | They need assumed contracts; 65 families (449 kernels) have none |
| 99.8% of floating-point instructions carry LLVM's `fast` flag | The compiler may reorder sums and assumes no NaN or infinity. Bit-exact equality is not a valid goal, and staying finite is a proof obligation |
| 5,196 of 44,812 Rust lines are in files without GPU handles, shared state or `unsafe` (text search, est.) | Decision logic has to be separated from GPU calls before translation |
| Aeneas does not support `unsafe`, interior mutability, concurrency, or breaks out of nested loops | Same consequence |

Tools found, none of them run on Uzu yet:

| Tool | Gives us | Limit |
| --- | --- | --- |
| [Aeneas](https://github.com/AeneasVerif/aeneas) | Safe Rust to Lean | Pins its own Rust nightly and Lean version |
| [AIRLean](https://github.com/qwopqwop200/AIRLean) | Evaluates compiled Metal code in Lean; finds races and bad accesses | Checks recorded inputs, not all sizes. Published in December 2026, with little outside use so far |
| [FloatLib](https://arxiv.org/abs/2609.19352) | Formats and rounding theorems | Support for `bfloat16` and its dependencies to be checked |
| [TensorLean](https://arxiv.org/abs/2612.05654), [LARK](https://arxiv.org/abs/2611.02028) | Proof methods for kernels at scale | NVIDIA code (LARK also AMD); not Metal |
| [WarpDRF](https://arxiv.org/abs/2610.07541) | Rules for race freedom with SIMD-group operations | Its tests ran on M1 and M4 |

## 3. Stages

```
0 probes ──┬── 1 host logic ─────────────────────┬── 5 whole model
           ├── 2 kernel safety ── 3 meaning ── 4 rounding ──┘
           └── 6 speed (independent)
7 upkeep runs from stage 1 on
```

### Stage 0. Two probes

Decides whether the rest is possible. Nothing in the engine changes.

**0a. Rust.** Put four functions we already modelled into a small crate without dependencies:
`plan_ngram_prefill_chunks`, `free_list_index`, `KVCacheState::accept`, `select_split_k`. Translate them with Aeneas and
prove each equal to our hand-written model.

- *Success:* at least 3 of 4, with no change to what the functions do.
- *Stop:* fewer than 2. Then stage 1 keeps hand-written models with vectors, and adds a bounded checker for the Rust.
- *Measure:* lines of proof per line of Rust, and which language features got in the way.

**0b. Metal.** Record the engine's existing Metal unit tests with AIRLean. Then plant five bugs, one at a time, in a
scratch copy: remove a barrier, shift an index by one, write one row twice, read an uninitialised threadgroup value,
overrun a stack array.

- *Success:* at least 4 of 5 found, no false alarm on the unmodified kernels, and a complete evaluation for at least
  half of the 65 families without tensor operations.
- *Stop:* otherwise. Then write our own evaluator for the 45 instructions, or drop stages 2 to 4.
- *Bonus:* run it on `context_ring_update`, whose barrier has no memory flag. That may settle an open question.

**0c. Versions.** Find one Lean version on which Aeneas, FloatLib and our proofs all build. If there is none, keep
separate packages that exchange only statements and vectors.

### Stage 1. Host logic

Move decisions out of the code that encodes GPU commands, into pure functions. Translate those.

1. **Every accepted config has a kernel.** This is the loader bug from phase 1, stated as a theorem. It fails until the
   bug is fixed.
2. **Dispatch plans are valid.** For every shape and chip class the plan covers the output exactly once, and fits the
   limits of its kernel.
3. **The KV cache is right after any sequence** of append, accept, rollback and wrap-around, not only after one step.
4. **Live memory blocks never overlap** in the allocator.
5. **Sampling parameters stay valid** after every conversion. This covers the sampler bug.
6. **Speculation is exact in discrete terms:** greedy decoding with a draft tree returns the same tokens as without it.

- *Done when:* all six are proved on translated code, and the engine's tests and benchmarks are unchanged.
- *Stop:* if separating the logic costs measurable speed, or reviewers reject the structure.

### Stage 2. Kernel safety

Define AIR in Lean, then prove kernels free of races and bad accesses for all sizes, not just recorded ones. The sizes a
kernel may assume are what stage 1 proves about the dispatch plan, so the two stages meet here.

Five pilot families, from easy to hard: `context_ring_update`, `prepare_interleaved_rows`, `gemm_split_k_reduce`,
`normalization`, `attention/matrix`.

- *Test of the definition:* run random kernels' inputs on the GPU and in Lean, and compare the results.
- *Done when:* the pilots are proved, then all 65 families without tensor operations.
- *Stop:* if three pilots need separate proofs for every variant, with nothing shared. Then keep the evaluator as a
  bug finder on recorded inputs, which is still worth having.

### Stage 3. Kernel meaning

State each kernel's formula over exact numbers and prove that the compiled code computes it. Start with the quantized
matmul, because it reads all the weights: the packed 8-row kernel, then the 8, 16 and 32-row tiles. Then normalization,
attention and sampling.

- *Tensor operations:* state Apple's operation as an assumption, and test it on an M5. Theorems that use it say so.
- *Done when:* the quantized matmul is proved for all row counts and sizes.
- *Stop:* set a token and time budget per family before starting, from what the pilots cost. LARK reports hundreds of
  millions of input tokens per kernel, so this is the stage most likely to be too expensive.

### Stage 4. Rounding

Bound the error for any order of summation, because the compiler may choose one. Prove that no intermediate value
overflows, given bounds on weights and activations.

- *Done when:* the matmul has a bound, real errors stay below it, and it is at most 100 times the largest error seen.
- *Use:* replaces hand-picked tolerances in the parity tests.
- *Stop:* if the bound is too loose to say anything about the sampled token. Report the bound per kernel and keep the
  end-to-end claim in exact arithmetic.

### Stage 5. Whole model

Pick one small architecture that Uzu already runs. Define it in Lean and prove that the sequence of kernels implements it.

1. Generating token by token with a cache equals computing the full sequence again.
2. Speculative sampling has the same distribution as plain sampling.
3. Top-k, top-p and min-p give the stated distribution.

- *Done when:* the top-level statement in section 1 is a Lean theorem for that architecture, with its assumptions printed.

### Stage 6. Speed

Independent of stages 2 to 5, and the one that pays off in tokens per second.

1. Extend the cost model from matmul to attention and mixture-of-experts kernels, with the same three limits: memory,
   compute and the longest chain of steps.
2. Fit its constants on each chip with a short benchmark.
3. Let Lean search the plans, prove which is fastest under the model, and generate the dispatch policy from that.

- *Done when:* the generated policy is never more than 5% slower than today's and faster somewhere, on two chips.
- *Known weakness:* the model was 21% to 33% too optimistic at 8 splits. It can rank plans but not yet predict times.

### Stage 7. Upkeep

- Continuous integration rebuilds the Lean code from source and checks proofs, axioms and vectors.
- A ledger lists every engine part with its level: none, modelled, tested with vectors, proved on generated code, composed.
- A broken proof blocks a change only for parts at the two highest levels.

## 4. Risks

| Risk | Sign | Response |
| --- | --- | --- |
| The engine changes faster than the proofs | The same proof breaks several times a month | Prove interfaces, not implementations; drop families that churn |
| Apple changes AIR with a toolchain update | The evaluator meets an unknown instruction | Pin the toolchain for proofs; fail loudly on anything unknown |
| A new tool is wrong | It misses a planted bug | Keep the planted bugs as a permanent test |
| Proofs grow without limit | Cost per family does not fall after the pilots | Stop at stage 2 |
| The specification itself is wrong | A proved part still fails a test | Keep comparing every specification with the GPU |

For scale: a cryptography project needed 237,000 lines of Lean for 16,700 lines of Rust, about 14 to 1
([arXiv 2609.15648](https://arxiv.org/abs/2609.15648)). Uzu's ratio may differ, and stage 0 gives the first figure.

## 5. Recommendation

1. Fix the two known bugs.
2. Run stage 0.
3. If it passes, do stage 1, the five pilots of stage 2, and stage 6.
4. Decide on stages 3 to 5 with the measured cost of the pilots in hand.

Stopping after step 3 already gives an engine that cannot load a model it has no kernel for, pilot kernels proved free of
races, and a dispatch policy derived from a model instead of tuned by hand.

## 6. Needed before stage 0

- Permission to install Aeneas, Charon and OCaml, with the Rust nightly they pin, in an isolated folder.
- Permission to install AIRLean. It loads its own library into the process it records, so read its source first and run
  it in an isolated environment.
- Later: an M5 for the tensor operations, and one chip from M1 to M4 for the speed work.
