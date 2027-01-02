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
| The release build has 818 Metal kernels in 71 families (source files; 95 by kernel name) | Proofs must be per family and generated per variant |
| Two families, `matmul/gemm` and `matmul/gemv`, hold 495 of the 818 | They need shared lemmas; the other 69 families hold 323 |
| The compiled code uses 45 LLVM instructions and 90 distinct built-ins | A Lean definition of this subset is a bounded task |
| 220 kernels in 6 families call Apple's tensor operations | They need assumed contracts; 65 families (449 kernels) have none |
| 99.8% of floating-point instructions carry LLVM's `fast` flag | The compiler may reorder sums and assumes no NaN or infinity. Bit-exact equality is not a valid goal, and staying finite is a proof obligation |
| 5,196 of 44,812 Rust lines are in files without GPU handles, shared state or `unsafe` (text search, est.) | Decision logic has to be separated from GPU calls before translation |
| Aeneas does not support `unsafe`, interior mutability, concurrency, or breaks out of nested loops | Same consequence |

Tools found before stage 0:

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

#### Results, January 2027

All three probes pass.

**0a.** Charon and Aeneas translate the engine crate itself, so no function had to be copied out. Two small edits were
needed: an iterator chain Aeneas cannot follow, and the split-K search moved into a function of its own. All four
functions are proved, plus the weight-format check. The proofs are 4 to 10 lines per line of Rust.

**0b.** AIRLean finds all five planted bugs, but not equally well:

| Planted bug | Kernel | Verdict |
| --- | --- | --- |
| Barrier removed | `DeltaNetUpdate` | Confirmed: three identical GPU runs differ |
| Row written twice | `VisionGatherRows` | Definite race, right line |
| Stack array one element short | `LinearizeTree` | Definite, right line. The kernel's own tests still pass |
| Index shifted | `TensorAddBias` | Confirmed when shifted by 2. A shift by 1 lands in the buffer's rounding and goes unseen |
| Uninitialised threadgroup value | `Normalization` | Only *suspect*, a level that does not fail a build |

On the unmodified kernels it reports nothing above *suspect* in 54 of 55 test groups; `quant_matmul_test` hit the time
limit. At least 40 of the 86 recorded families are evaluated completely on some input. The rest are sampled.

Three things to know before relying on it:

- The engine places small buffers inside shared 1 MiB blocks. Neither AIRLean nor Apple's shader validation sees an
  overrun from one into the next. The probe ran a build with one Metal buffer per allocation.
- It does not know `__metal_supports_family`. The probe replaced those checks with constants for the M3 Ultra.
- It treats a barrier without a memory flag as a full barrier, so it cannot settle the question about
  `context_ring_update`. That kernel had no test. It now matches the Lean model on 209 cases.

**0c.** Everything of ours builds on Lean 4.38.0-rc2, the version Aeneas pins. AIRLean needs 4.34.1 and stays separate.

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

| Claim | State |
| --- | --- |
| 1 | Proved for affine weights on translated code. The loader calls the check, but that call is not itself translated |
| 2 | Proved for the split of `K`, for every shape, tile and target, for calls that return. The choice of the tile itself is not translated: Aeneas fails on it |
| 3 | Proved for any sequence of batches. `skip`, which leaves rows unwritten on purpose, is not covered |
| 4 | Proved on translated code for any sequence of calls that return. That a call never panics is not proved; a randomised test covers it. The lock and the `Drop` of a block are outside the translation |
| 5 | Proved on translated code for the integer parameters. The float ones are checked by tests: Aeneas has no model for floats |
| 6 | Proved on translated code for any draft tree, and for any deterministic sampler, not only a greedy one. Assumes that a row of a pass gives what the sampler gives after the same tokens, which is a claim about kernels |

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

#### State, January 2027

Three of the five pilots are proved on the compiled code, for all sizes and every order of steps, and nine more
families. All proofs also give the result of the kernel, so they cover claim C up to rounding.

| Pilot | State |
| --- | --- |
| `context_ring_update` | Proved: equals the CPU version, for 256 threads |
| `prepare_interleaved_rows` | Proved for its three widths with one shared proof |
| `gemm_split_k_reduce` | Proved for `float`, without the Hadamard transform, which needs a SIMD-group operation |
| `normalization`, `attention/matrix` | Not started. They need SIMD-group operations and threadgroup memory |

- *Coverage:* the definition of AIR now has floats, vectors, signed numbers and function constants. By it, 34 of the
  95 families have at least one kernel without an unknown instruction. Twelve families are proved. The most frequent
  gaps are SIMD-group functions, `switch`, and addresses computed inside an instruction.
- *Cost of a proof:* a generic rule computes what has to be shown about a kernel as plain arithmetic. A kernel without
  loops takes about 30 lines, one with a loop 80 to 250.
- *Test of the definition:* ten kernels run on the GPU and in Lean with the same inputs and agree in every bit. Two
  more do so on 645 runs of the golden vectors, in three orders of steps.
- *Planted mistakes:* the proofs rejected all nine that were tried. Running the kernels finds most, but not two threads
  that write the same value to one place, which no comparison of results can show.
- *Closed:* `context_ring_update` needs every thread to have read the header before thread 0 writes it, but its barrier
  had `mem_flags::mem_none`, which does not promise that. No wrong result was seen. The barrier now names device memory,
  which costs no measurable time, and the model no longer accepts a barrier without that flag.
- *Not proved:* that the kernels finish.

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

#### First result, January 2027

The model says that a 16-row tile is never slower than the 8-row one for 9 to 16 rows
(`sixteen_row_tile_dominates`), and the policy did not use it for quantized weights. Measurements agree only on part of
the shapes, so the policy now takes it only there:

| Condition | Value | Why |
| --- | --- | --- |
| Columns | 4096 and up | Below that it was up to 10% slower |
| Weights | 8-bit; 4-bit below 16384 columns or with `K` of 1536 and up | On the other 4-bit shapes it was up to 10% slower |
| Split of `K` | At least 4 parts | With fewer, it is slower on most shapes |
| GPU | 80 cores and up, without MXU | Only an M3 Ultra was available |

On these shapes the product takes 1.03 to 2.16 times less time than before (M3 Ultra, 9 and 16 rows). These are times of
one matrix product, not tokens per second.

What it costs:

- Above 8192 columns `K` was not split before. Partial sums are stored in `bfloat16`, so the difference from the CPU
  result grows there about threefold in root mean square, to the level narrower matrices already have.
- The partial sums need up to 8 times the output as scratch memory: 32 MB for 16 rows and 131072 columns.

#### Second result: the price of a split

The model now has a term for the reduce: a fixed time, and a time per part that grows with the output. `Roofline.lean`,
section 7, proves what follows from it, such as where more parts stop helping. Fitted to 262 measurements of the 16-row
tile on the M3 Ultra:

| | Without the term | With it |
| --- | --- | --- |
| Median error of the time | 9.4% | 7.6% |
| Largest error | 53.9% | 30.1% |
| Time lost by taking the split the model prefers, mean over 59 shapes | 20.5% | 4.6% |
| The same, worst shape | 155% | 37.1% |

With constants from one set of shapes and a test on the other, the loss was 0.4% in one direction and 25% in the other:
narrow shapes do not predict from wide ones and back equally well. So the model is not good enough to generate the
policy.

#### Third result: attention for short prompts

Attention was measured against the same limits, with `int8` keys and values. A prompt of 65 to 128 tokens was furthest
from them: 72 tokens after 12288 took 6 times the compute limit. With 36 threadgroups for 80 cores, over half of the GPU
had no work (section 8 of `Roofline.lean`). The policy split the keys only from 16384 keys up. It now also splits them
below that:

| Condition | Value | Why |
| --- | --- | --- |
| Tokens in the batch | 65 and up | Smaller batches have their own rule, and other split counts took at most 17% less time there |
| Cached tokens | 512 and up | Without a cache it was up to 15% slower on some shapes |
| Parts | 4 threadgroups per core, at least 3 without a sliding window | With a window, 3 parts on a full GPU were up to 10% slower |
| GPU | 80 cores and up, without MXU | Only an M3 Ultra was available |

Time before divided by time now, where the rule applies:

| Heads, head size | 65 tokens | 128 tokens | 500 tokens | 2048 tokens |
| --- | --- | --- | --- | --- |
| 16 and 4, 256 | 2.3 to 3.6 | 1.4 to 1.6 | 1.10 to 1.19 | 1.05 to 1.11 |
| 16 and 8, 128 | 2.3 to 4.7 | 1.9 to 3.2 | 1.14 to 1.25 | 1.06 to 1.07 |
| 8 and 4, 256, window of 1024 | 2.1 to 2.7 | 2.0 to 2.1 | 1.08 to 1.10 | unchanged |

These are times of the attention core alone, not tokens per second, and two runs of one case differ by up to 4%. Each
part needs its own scratch output, within the existing limit of 256 MB.

#### Fourth result: stacked projections on chips with a matrix unit

Our rules above all exclude chips with a matrix unit (MXU: M5 and later). This change is for them, and was found by
reading the code with the model of idle cores in hand.

Glimmer stores queries, keys with values, and the gate as three matrices that write their own columns of one output;
Qwen4 does the same in its attention and DeltaNet layers. The engine saw each write as one range of memory, so for two
or more rows the parts seemed to overlap and ran one after another. Only the kernel for M3 and M4 was exempt. The keys
and values of Glimmer are 32 threadgroups for 16 rows: alone on the 40 cores of an M5 Max, or the 80 of an M5 Ultra,
they leave the rest idle.

Now every matrix product and output rotation with up to 64 rows records the bytes of each row it writes, and all inputs
of a stack are prepared before its products. `Hazards.lean` proves that dispatches without a barrier between them never
race (`no_race`), that the recorded bytes are the written ones (`mem_expand_rows`), and that parts get no barrier
(`parts_run_together`). That the kernels write only inside their columns is proved for every kernel that this concerns,
see [where kernels write](README.md#where-kernels-write).

There is no MXU here, so this is the same change on the M3 Ultra, as time of one projection with the new rule divided by
the time with one range per write, for all kernels. Medians of 20 runs of 30 projections:

| Projection | 2 rows | 4 rows | 8 rows | 16 rows | 32 rows | 64 rows |
| --- | --- | --- | --- | --- | --- | --- |
| Glimmer attention | 0.74 | 0.74 | 0.76 | 0.71 | 0.79 | 0.75 |
| Qwen4 attention | 0.73 | 0.72 | 0.71 | 0.88 | 0.85 | 0.89 |
| Qwen4 DeltaNet input | 0.89 | 0.87 | 0.87 | 1.00 | 1.00 | 1.00 |

- On M3 and M4 the Glimmer row is not a gain, because that kernel was exempt already. Qwen4 gains there up to 8 rows:
  0.82 to 0.84 and 0.86 to 0.89 of the time before.
- With 1 row nothing changes. Above 64 rows nothing changes either: from 256 rows on, the gain would be at most 6% of
  the projection, and tracking every row costs CPU time.
- These are times of one projection. Tokens per second on the M5 and M6 are not measured yet.

What the proof took:

- 16714 stores in 525 compiled kernels need 2546 different certificates. Finding them takes about a minute on 32 cores,
  and Lean checks them in 20 seconds.
- No kernel writes outside its columns.
- A proof about a store that never happens says nothing, so a random search looked for a thread that performs each store.
  It found one, or the reason why there is none, for 11542 stores. For the other 5172 it found neither. Those that we
  looked at are ordinary code behind several loops, which a random search rarely gets through.

#### To be measured

On the fleet, this branch and `main`, which is where the branch starts, in the same hours. Only hosts with a matrix unit:

```bash
for ref in darkolorin-lean main; do
  gh workflow run release-bench.yml --ref $ref -f arguments="-h macs-fleet/bench-m5* macs-fleet/bench-m6* -e uzu \
-m Muse-Glimmer-1.5-30B-S Muse-Glimmer-1.5-30B-XS Qwen4-35B-A3B-S \
-d oneoff/london-summary^+3 oneoff/pp32768^+3 spec:mirai-mixture-fast^3 --filter-ram"
done
```

The unit tests for the matrix unit return at once on a Mac without one, and count as passed. Continuous integration
takes any free Mac, from M1 to M6. So a green run says something about these kernels only if its log of the job
`macos (metal)` has an `m5` or `m6` in the line `Machine name`:

```bash
gh workflow run tests.yml --ref darkolorin-lean
```

#### End to end

Qwen3.5-4B-M on the M3 Ultra, commit `33d8132c` against `64971bac`, alternating, 18 measurements of each case and
version. Another program used part of the GPU all the time, so small differences mean nothing. Time to the first token
of a follow-up message:

| Cached + new tokens | Before, ms | After, ms | Change (95% interval) |
| --- | --- | --- | --- |
| 512 + 100 | 63.5 | 63.6 | +0.3% (-3.1 to +2.5) |
| 2048 + 64, no new rule applies | 37.7 | 38.5 | +2.2% (-1.1 to +6.0) |
| 2048 + 100 | 66.9 | 65.7 | -1.8% (-3.3 to -0.1) |
| 2048 + 300 | 151.7 | 152.8 | +0.7% (-0.7 to +3.9) |
| 4096 + 100 | 71.1 | 68.1 | -4.3% (-5.7 to -1.4) |
| 8192 + 100 | 77.1 | 72.1 | -6.5% (-8.3 to -4.1) |
| 8192 + 300 | 166.1 | 167.4 | +0.8% (-0.6 to +2.5) |

- Attention is only part of the work, and most layers of this model have none. So 2 to 4 times in the kernel became 4 to
  6% here. A model with attention in every layer was not measured.
- Whole prompts of 2048 and 8192 tokens and a long summary, with benchman: prefill and first token within 1%. Decoding
  was 7% faster in one pair of runs and 7% slower in the other, which is noise.
- Peak memory grew from 3.98 to 4.11 GiB in both pairs of runs, probably for the partial results of the split.
- In three of the seven cases the greedy text changes. The old version changes its text in the same way when only the
  boundary between cached and new tokens moves, so these are near ties decided by rounding.

The policy is still tuned by hand and the second chip is missing, so the stage is not done.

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

1. Fix the two known bugs. *Done, January 2027; a third was found and fixed on the way.*
2. Run stage 0. *Done: it passed.*
3. If it passes, do stage 1, the five pilots of stage 2, and stage 6.
4. Decide on stages 3 to 5 with the measured cost of the pilots in hand.

Stopping after step 3 already gives an engine that cannot load a model it has no kernel for, pilot kernels proved free of
races, and a dispatch policy derived from a model instead of tuned by hand.

## 6. Needed

The first two were given and used for stage 0.

- Permission to install Aeneas, Charon and OCaml, with the Rust nightly they pin, in an isolated folder.
- Permission to install AIRLean. It loads its own library into the process it records, so read its source first and run
  it in an isolated environment.
- Later: an M5 for the tensor operations, and one chip from M1 to M4 for the speed work.
