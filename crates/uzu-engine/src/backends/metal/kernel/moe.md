# `moe.metal` Correctness & Liveness Assumptions

`moe.metal` (with `moe.rs` and `moe_prepare.metal`) executes the entire MoE block in a single persistent Metal compute dispatch (`workers = 4 * gpu_core_count` threadgroups × 4 SIMDgroups). This document records everything the kernel relies on for **correct results** and **liveness (not hanging)** that is **not guaranteed by the Metal Shading Language (MSL) specification** or public Apple API docs.

---

## 1. Liveness & Forward Progress (Non-Hanging)

MSL provides **no forward-progress guarantee across threadgroups**. A spinning threadgroup can legally starve an unscheduled threadgroup forever. `moe.metal` contains eight cross-threadgroup spin loops:

- `grid_barrier`: `&sync.hidden_ready` (`batch > 8`) and `&sync.output_ready` (`batch > 1`)
- `grid_wait`: `&sync.accum_cleared`, `&sync.offsets_ready`, `&sync.pairs_ready`, and `ctx.arrivals + 16` (`batch == 1`)
- `simd_wait`: per-chunk `hidden_blocks_done` (`batch = 2..8`) and `ctx.arrivals + (2 + slot) * 16` (`batch == 1`)
- `route_matrix_batch`: `while (atomic_load_explicit(arrived, memory_order_relaxed) != expected)`
- `read_ahead`: `while (atomic_fetch_add_explicit(router_arrivals, 0u, memory_order_relaxed) < router_producers / 2)`

Termination requires all of the following undocumented Apple GPU / CDM behaviors:

1. **Full-grid simultaneous co-residency (`4 * gpu_core_count` TGs × 4 SGs = 16 SGs/core):**
   - CDM must admit all `workers` threadgroups concurrently across cores so no producer TG sits queued behind a spinning consumer TG.
   - **Exact even CDM placement (4 TGs on every core, never 5 on one core):**
     On M5 Max (`g17s`), all 16 SGs/core fit even at the architectural max of 126 registers/lane (2,016 register rows/core), **so 16 SGs/core has no register-occupancy cliff on M5 Max**. However, a 5th TG on the same core (20 SGs/core) exceeds the ~1,920-row register budget whenever touched registers exceed ~96 (and `moe.metal` uses ~116–124 regs on batched variants), causing the excess SGs to stall until an earlier TG exits → **deadlock**. We therefore rely on the undocumented CDM behavior that launching an exact multiple of 4 TGs/core places strictly 4 TGs on every core (never 5+3).
   - **Per-core threadgroup memory budget (`tgm`):**
     On M5 Max, a core's threadgroup-memory budget is 114,688 B (28,672 B/TG at 4 TGs/core), counted by declared size; exceeding it queues the 4th TG until another finishes → **deadlock**. `moe.metal` currently declares at most `32 * 64 * 4 = 8,192 B`/TG (plenty of headroom on M5 Max, but unverified on older/smaller Apple GPUs with smaller per-core TG SRAM).
   - **Other Apple GPUs, accurate `gpu_core_count`, and unstarved scheduling:**
     The 2,016-row register budget, 114,688 B/core TG SRAM, and exact 4-per-core placement are only measured on M5 Max (`g17s`) in isolation. On other Apple GPUs (M1–M4, M5 base, M5 Ultra), if `context.gpu_core_count` over-reports active cores, or if concurrent GPU workloads / higher-priority queues occupy cores or register rows so `< workers` TGs can run concurrently, spinning TGs can hold cores until macOS's GPU watchdog kills the command buffer.

2. **Pipelined `up → down` without a global barrier (`batch <= 8`):**
   - At `batch == 1` (`decode_token`) and `batch = 2..8` (`for_each_expert_block` → `run_down_projection`), workers fall straight into `down` as soon as no unclaimed `up` blocks remain, waiting per chunk via `simd_wait(..., hidden_blocks)`.
   - Termination relies on independent forward progress of every co-resident TG still finishing its claimed `up` blocks (deadlock-free because every TG completes all `up` blocks it claims before entering `down`), and exact 1-to-1 producer counts:
     - `batch == 1`: `total_up = active * hidden_blocks` publishes `(2 + slot) * 16` exactly `hidden_blocks` times per slot.
     - `batch = 2..8`: `hidden_blocks_done(ctx, w)` indexes by `w.token_slot(ctx.grouped_pairs, 0)` (`pair.x * num_active + pair.y`). This relies on `(pair.x, pair.y)` for `i = 0` being unique across every active chunk: shared chunks use `(0, expert)` with `expert < num_shared`; ungrouped routed chunks use `(token, slot)` with `slot >= num_shared`; grouped `batch <= 8` chunks use `grouped_pairs[e * batch + 0]`, unique because each `(token, slot)` selects at most one routed expert `e`.

3. **Compiler non-hoisting of spin-wait loops:**
   - `grid_wait`, `simd_wait`, `grid_barrier`, and `read_ahead` poll with `atomic_fetch_add_explicit(..., 0u, memory_order_relaxed)` so LLVM cannot hoist the load and AGX avoids per-core L2 line queueing on contended words.
   - `route_matrix_batch` polls with `while (atomic_load_explicit(arrived, memory_order_relaxed) != expected) {}`: relies on LLVM not hoisting a relaxed `atomic_load`, tolerates per-core L2 line queueing on `arrived`, and relies on `arrived` reaching `expected = row_tiles * k_splits` without overshooting.

4. **Single-entry `grid_barrier`:**
   - `grid_barrier` resets `*arrivals = 0` in the last arriving TG while peers spin on `!= 0u`. This is only hang-free because each barrier counter (`sync.hidden_ready`, `sync.output_ready`) is entered at most once per dispatch; re-entering a barrier before all peers exit `!= 0u` can trap slow peers forever.

---

## 2. Cross-Threadgroup Memory Model & Cache Coherence

MSL only specifies `threadgroup_barrier` within one threadgroup and does not formally specify cross-threadgroup release/acquire visibility over plain `device` stores. `moe.metal` relies on empirical Apple GPU (Metal 4.1) behavior:

1. **Relaxed device atomics bypass private per-core L1 to coherent L2:**
   - All `atomic_store_explicit`, `atomic_load_explicit`, and `atomic_fetch_add_explicit` operations on `counters`, `logits`, and `down_accum` are assumed to bypass per-core L1 and serialize in L2 across all cores and dies.
   - `logits` and `down_accum` use relaxed atomic accesses ordered solely by separate release / `acq_rel` / acquire arrival counters.

2. **Single-lane `release`/`acquire` + `mem_device` barrier flushes/invalidates L1 for the whole TG/SG:**
   - Plain `coherent(device)` buffers (`routed_work`, `grouped_pairs`, `expert_ids`, `expert_scores`, `hidden_output`) are written by all 32 lanes (and all 4 SGs in `GateUpBlock::activate`), followed by `threadgroup_barrier(mem_flags::mem_device)` or `simdgroup_barrier(mem_flags::mem_device)`, followed by a **single lane** (`sg == 0 && lane == 0` or `lane == 0`) executing `atomic_fetch_add_explicit(..., memory_order_release, mem_flags::mem_device)` (or `acq_rel`).
   - Consumers execute `atomic_thread_fence(mem_flags::mem_device, memory_order_acquire, thread_scope_device)` on **one lane**, followed by `threadgroup_barrier(mem_flags::mem_device)` or `simdgroup_barrier(mem_flags::mem_device)`, then read those `coherent(device)` buffers with plain loads across all lanes/SGs.
   - Relies on Apple GPU's per-core L1 flush/invalidate scope covering all lanes/SGs of the core once ordered by the TG/SG barrier, and on `coherent(device)` maintaining coherence across multi-die (Ultra) interconnects. (`output` omits `coherent(device)` because each element is written once and never read back within the dispatch.)

3. **Transitive 3-TG happens-before for `expert_ids` (`batch > 8`):**
   - Activator TGs write `expert_ids` in `route_token` → `last_producer(&sync.routing_done, participants)` (`acq_rel`) → last TG publishes `&sync.offsets_ready` (`release`) → all `participants` acquire `&sync.offsets_ready` (`acquire`) before reading `expert_ids` in `group_routed_experts`. Relies on transitive cross-TG release/acquire ordering (`A → L → B`).

4. **`tgm` WAR ordering across `mem_device`-only barriers:**
   - `read_ahead` writes `ctx.tgm[sg * 32 + lane]` (also relying on LLVM not dead-store-eliminating the write, for performance), followed only by `grid_wait`'s `threadgroup_barrier(mem_flags::mem_device)` (not `mem_threadgroup`) before `GateUpBlock` overwrites `tgm`.
   - Similarly in `decode_token`, `GateUpBlock::activate` reads `tgm`, followed by `threadgroup_barrier(mem_flags::mem_device)` before `down_resident_block` writes `ctx.tgm + sg * 32`.
   - Relies on `threadgroup_barrier(mem_flags::mem_device)` retiring prior TG memory accesses before post-barrier TG writes on Apple GPUs.

---

## 3. Undocumented Hardware ISA, Intrinsics & ABI Layouts

1. **AGX3 NAX intrinsic (`fgemm16x16x16` via `common/nax.h` + `intrinsics.metalar`):**
   - Undocumented G17 (`MTLGPUFamilyApple10`) instruction (`BF16 × F16 → FP32` and `BF16 × BF16 → FP32`).
   - Relies on exact undocumented lane-to-matrix register mapping (`lane_cell(lane)` = `((lane & 16)/4 + (lane/2)%4, (lane & 8)/4 + (lane & 1))`, `Tile<16>` `lo`/`hi` mapping to rows `cell.x` / `cell.x + 8` and cols `cell.y * 4 .. cell.y * 4 + 3`).
   - **Layout coupling:** `AUTOVARIANTS(SIDE, if context.supports_mxu { 16 } else { 8 })` is strictly coupled to `MetalMoeKernel::prepare_weights` (`moe.rs`) running `MoePrepareExperts` iff `context.supports_mxu`. `SIDE == 16` (`project_u4_nax`) requires `MoePrepareExperts`-tiled weights; `SIDE == 8` (`u4_dot_rows`) requires untiled row-major weights. Mismatch silently produces wrong outputs.

2. **AGX3 per-load cache-control intrinsic (`load_cache_control` via `common/cache_control.h` + `intrinsics.metalar`):**
   - Undocumented `@llvm.agx3.load.with.cachectl.global` (`Cached = 0`, `BypassL1 = 1`, `BypassL1L2 = 3`).
   - Correctness relies on weight buffers having been written in a prior command buffer (`prepare_weights`), so L1/L2 bypass cannot observe stale lines. (`read_ahead` additionally relies, for performance, on `BypassL1L2` still populating/hitting the SoC SLC.)

3. **Non-MXU `simdgroup_float8x8` internal layout (`router_mma<Tile<8>>`):**
   - `(thread float2&)m.thread_elements()` relies on `metal::simdgroup_float8x8`'s undocumented per-lane element layout matching `lane_cell(lane)` on Apple GPUs.

4. **Bit-level IEEE-754 & endianness tricks:**
   - `unpack_u4_to_bf16_plus128`: ORing `0x4300` into BF16 yields exact `128.0 + q` for `q ∈ [0, 15]`.
   - `project_u4_nax` `unpack`: ORing `0x6400` into FP16 yields exact `1024.0 + q`; subtracting `as_type<half>(0x6400 | zp)` gives exact `q - zp ∈ [-15, 15]` with zero rounding.
   - `MoePrepareExperts` packs even nibbles into low 16 bits and odd nibbles into high 16 bits of each `uint`; `unpack` assumes little-endian halfword order in `as_type<F16x8>(uint4)`.

---

## 4. Buffer Aliasing, Alignment & Unchecked Preconditions

1. **`counters` (`allocate_constant` in `moe.rs`) as GPU-writable, type-punned, single-use scratch:**
   - Relies on `command_buffer.allocate_constant(...)` returning a **GPU-writable** `storageModeShared` buffer (not read-only constant memory) that is **64-byte aligned** (`alignas(64) struct BatchSync`; `allocate_constant` aligns to `min(size, 64).next_power_of_two()`, which is 64 B since `counters` is always ≥ 256 B).
   - Relies on CPU writes (`counters.as_slice_mut::<u32>().fill(0)`) being coherent to the GPU at commit without an explicit flush.
   - Type-puns `device atomic_uint*` to `device atomic_float*` for split-router logits (relying on IEEE-754 `+0.0f == 0u` and `sizeof == 4`) and to `device BatchSync*`.
   - Strictly **single-use per dispatch** — `counters` must arrive zeroed on every dispatch (`expert_counts`, `active_expert_count`, split `logits`, `arrivals`, and `BatchSync` are not re-zeroed on exit).

2. **Pointer reinterpretation & alignment invariants:**
   - `input`, `router_weights`, `hidden_output`: 16-byte aligned (`uint4*`).
   - `up_weights`, `down_weights`: 256-byte aligned per 16-row tile (`uint4*`/`uint2*`, guaranteed by `model_dim % 32 == 0`, `hidden_dim % 32 == 0`, `row0 % 16 == 0`).
   - `scales`: 8-byte aligned (`bfloat4*` / `vec<bfloat, Rows>*`); `zero_points`: 2-byte aligned (`ushort*` for `Rows = 4`).
   - `routed_work` → `RoutedChunk*` (4-byte aligned); `tgm` → `float4*` (16-byte aligned at `sg * 16 + col` with `col % 4 == 0`).

3. **Unchecked numeric & shape preconditions (violations cause OOB corruption or hangs):**
   - **Finite (non-`NaN`, `> -INFINITY`) router logits (`route_token`, `common/logit.h`):**
     `Logit::LOWEST` is `{-INFINITY, 0xFFFFFFFF}`. If all routed logits for a token are `NaN` or `-INFINITY`, `held[i] > best.value` is false for every expert, `winner.index` stays `0xFFFFFFFF`, and `record_routed_pair` performs **out-of-bounds atomic RMWs and stores** at `expert_counts[0xFFFFFFFF]` and `grouped_pairs[0xFFFFFFFF * batch]`.
   - **`1 <= batch_dim <= 1024`:** `batch_dim <= 1024` is asserted in `moe.rs`, `batch_dim >= 1` is not (`batch_dim == 0` underflows `w.chunk_m - 1`).
   - **`1 <= num_routed_active <= num_routed`:** not asserted in `moe.rs` (`num_routed == 0` underflows `end_row - 1` in `route_matrix_batch`; `num_routed_active > num_routed` selects `Logit::LOWEST` with `index = 0xFFFFFFFF` → OOB corruption).
   - **Asserted invariants in `moe.rs` that `moe.metal` hard-depends on:**
     - `num_shared + num_routed_active <= 256` (8-bit `slot` packing in `(token << 8) | slot`).
     - `model_dim % 32 == 0`, `hidden_dim % 32 == 0`, `model_dim > 256`, `num_shared + num_routed > 1` (Hadamard-32 blocks, tile alignment, `dequant_params` vector loads, `read_ahead` 512 B block division).
   - **Host/device layout lockstep:** `MetalMoeKernel::router_parts` and `arrival_words` in `moe.rs` must match `count_words`, `split_logit_words`, `sync`, and `hidden_blocks_done` offsets in `moe.metal`.

---

## 5. Highest-Risk Fragilities

| Item | Failure mode if violated | Where |
|---|---|---|
| Exact even 4-TG/core CDM placement (never 5 TGs on one core at >96 regs) | 20 SGs/core exceeds ~1,920 register rows → excess SGs stall until an earlier TG exits → **GPU hang** | `AUTOSPECIALIZE(4 * context.gpu_core_count)`, all cross-TG syncs |
| Per-core TG memory (`≤ 28,672 B`/TG on M5 Max; currently `8,192 B` max) and unverified M1–M4 / M5 base / M5 Ultra limits | 4th TG queued until another exits → **GPU hang** | `moe.metal` `KERNEL(Moe)` `THREADGROUP(...)` |
| External GPU load starving full-grid CDM admission | Spinning TGs starve unscheduled TGs → **GPU hang / watchdog kill** | all cross-TG syncs |
| All-`NaN` / `-INF` router logits or `num_routed_active > num_routed` | `winner.index == 0xFFFFFFFF` → **OOB GPU memory corruption** | `route_token`, `record_routed_pair`, `logit.h` |
| `route_matrix_batch` polling with `atomic_load_explicit` (`!= expected`) | Compiler hoist risk + per-core L2 line queueing | `route_matrix_batch` |
| Single-lane `release`/`acquire` + `mem_device` barrier flushing all lanes'/SGs' `coherent(device)` stores | Stale reads if future GPU narrows per-core L1 flush scope | `grid_publish`, `grid_wait`, `simd_wait`, `last_producer` |
| `SIDE == 16` ↔ `MoePrepareExperts` layout coupling | Silent wrong outputs if mismatched | `moe.rs::prepare_weights`, `moe.metal` `AUTOVARIANTS` |
