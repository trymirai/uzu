#include "../common/mega.h"
#include "moe_tree.h"

#define MOE_SIMDGROUPS 4

constexpr uint matrix_side(MetalMatmul matmul) { return is_mxu(matmul) ? 16u : 8u; }

struct MoeShape {
  uint batch, model_dim, hidden_dim, num_shared, num_routed, num_routed_active;
  bool has_shared_gate, has_bias, has_tree_set, stream_scales;
  MoeExpertFormat expert_format;
  uzu::moe::MoeRoutingMode routing_mode;
  float weight_scale, mass_floor;
  ExpertActivation activation;

  // Without a tree every slot in a one-token batch is live. Use its ID directly.
  METAL_FUNC bool direct() const { return batch == 1 && !has_tree_set; }
  METAL_FUNC uint num_active() const { return num_shared + num_routed_active; }
  METAL_FUNC uint hidden_blocks() const { return hidden_dim / 32u; }
  METAL_FUNC uint hidden_ready_blocks() const {
    return expert_format == MoeExpertFormat::MiraiS ? (hidden_dim / 128u) : (hidden_dim / 32u);
  }
};

// Gate/up and the 128-wide Hadamard projection share a block across
// the threadgroup. Other down blocks belong to individual SIMD groups.
struct ProjectionGrid {
  uint workers, worker, sg, lane;
  threadgroup float* scratch;

  METAL_FUNC uint claim(device atomic_uint* queue, bool cooperative) const {
    if (!cooperative) {
      uint next = lane == 0 ? atomic_fetch_add_explicit(queue, 1u, memory_order_relaxed) : 0;
      return simd_broadcast_first(next);
    }

    // The projection also uses this storage. Wait before overwriting it
    // and let every SIMD group read the new index before reuse.
    auto& shared = *reinterpret_cast<threadgroup uint*>(scratch);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lane == 0)
      shared = atomic_fetch_add_explicit(queue, 1u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint next = shared;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return next;
  }

  template <typename Visit>
  METAL_FUNC void run(device atomic_uint* queue, uint begin, uint end, bool cooperative, Visit visit) const {
    // Assign the first block statically, then balance the rest from the queue.
    const uint id = cooperative ? worker : worker * MOE_SIMDGROUPS + sg;
    const uint queued = begin + (cooperative ? workers : workers * MOE_SIMDGROUPS);
    for (uint b = begin + id; b < end;) {
      visit(b);
      if (queued >= end)
        break;
      b = queued + claim(queue, cooperative);
    }
  }
};

struct RouterSchedule {
  uint workers, row_groups, token_tiles, tiles, k_splits;
};

struct MoeCtx {
  const device uint4* input_pkts;
  const constant uzu::moe::MoeWeights* w;
  const device MoeTailBitingExpert* tb_up;
  const device MoeTailBitingExpert* tb_down;
  const device uzu::trie::TrieNode* trie;
  const constant uzu::moe::MoeScratch* scratch;
  device atomic_uint* arrivals;
  device atomic_uint* expert_counts;
  threadgroup float* tgm;
  MoeShape sh;

  METAL_FUNC RouterLogits router_row(uint token, uint parts) const {
    return {scratch->logits + token * sh.num_routed, parts, sh.batch * sh.num_routed};
  }

  METAL_FUNC ExpertSlots slots(uint token) const {
    uint base = token * sh.num_active();
    return {scratch->expert_ids + base, scratch->expert_scores + base, sh.num_shared};
  }

  METAL_FUNC void route_shared(uint token, uint lane) const {
    slots(token)
        .route_shared(input_pkts + token * (sh.model_dim / 8), w->gate_weights, sh.model_dim, sh.has_shared_gate, lane);
  }

  METAL_FUNC const device uint4* router_weight_pkts() const {
    return reinterpret_cast<const device uint4*>(w->router_weights);
  }

  METAL_FUNC const coherent(device) device uint4* expert_input_pkts() const {
    return sh.expert_format == MoeExpertFormat::MiraiS
               ? reinterpret_cast<const coherent(device) device uint4*>(scratch->rotated_input)
               : reinterpret_cast<const coherent(device) device uint4*>(input_pkts);
  }

  METAL_FUNC coherent(device) device float2* scales(bool up) const {
    return reinterpret_cast<coherent(device) device float2*>(up ? scratch->input_scales : scratch->hidden_scales);
  }

  METAL_FUNC ExpertSlice up_expert(uint e) const {
    return expert_projection<true>(*w, e, sh.num_shared, sh.model_dim, 2 * sh.hidden_dim, sh.expert_format);
  }

  METAL_FUNC ExpertSlice down_expert(uint e) const {
    return expert_projection<false>(*w, e, sh.num_shared, sh.hidden_dim, sh.model_dim, sh.expert_format);
  }

  METAL_FUNC TailBitingSlice up_tail_biting(uint e) const {
    return tail_biting_projection<true>(*w, tb_up, e, sh.num_shared, sh.model_dim, 2 * sh.hidden_dim);
  }

  METAL_FUNC TailBitingSlice down_tail_biting(uint e) const {
    return tail_biting_projection<false>(*w, tb_down, e, sh.num_shared, sh.hidden_dim, sh.model_dim);
  }

  METAL_FUNC device atomic_uint* chunk_arrivals() const { return arrivals + (sh.batch + 4) * 16; }
  METAL_FUNC device atomic_uint* active_expert_count() const { return expert_counts + sh.num_routed; }

  METAL_FUNC void record(uint token, uint slot, uint expert) const {
    if (!sh.direct())
      RoutedPairs{scratch->routes, expert_counts, sh.batch, sh.num_routed, active_expert_count()}
          .append(token, slot, expert);
  }

  METAL_FUNC uint routed_chunks() const {
    return sh.direct() ? sh.num_routed_active : atomic_load_explicit(active_expert_count(), memory_order_relaxed);
  }

  METAL_FUNC const coherent(device) device uint4* hidden_pkts() const {
    return reinterpret_cast<const coherent(device) device uint4*>(scratch->hidden_output);
  }
};

struct BatchSync {
  alignas(64) atomic_uint pairs_ready;
  alignas(64) atomic_uint gate_up_queue;
  alignas(64) atomic_uint down_queue;
  alignas(64) atomic_uint input_ready;
};
static_assert(sizeof(BatchSync) == 4 * 64);

// Each expert needs at most one chunk. Shared chunks cover all tokens.
METAL_FUNC WorkChunk decode_work_chunk(uint b, uint blocks_per_chunk, MoeCtx ctx) {
  uint index = b / blocks_per_chunk;
  if (index < ctx.sh.num_shared)
    return WorkChunk{index, b % blocks_per_chunk, index, ctx.sh.batch};
  if (ctx.sh.direct())
    return WorkChunk{ctx.scratch->expert_ids[index], b % blocks_per_chunk, index, 1};
  uint e = ctx.scratch->routes[ctx.sh.batch * ctx.sh.num_routed + index - ctx.sh.num_shared];
  uint count = atomic_load_explicit(ctx.expert_counts + e, memory_order_relaxed);
  return WorkChunk{ctx.sh.num_shared + e, b % blocks_per_chunk, e * ctx.sh.batch, count, ctx.scratch->routes};
}

METAL_FUNC void route_token(MoeCtx ctx, uint token, uint lane, uint parts = 1) {
  MoeRouter
      router{ctx.sh.num_routed, ctx.sh.num_routed_active, ctx.sh.routing_mode, ctx.sh.weight_scale, ctx.w->expert_bias};
  router.select(ctx.router_row(token, parts), ctx.slots(token), lane, [&](uint slot, uint expert) {
    ctx.record(token, slot, expert);
  });
}

// A small tree keeps one row of scores per expert in registers. Nodes
// share only their normalization constants and the current top-K cutoff.
struct TreeSetTgm {
  TreeSet selected;
  TreeMass norm[16];
  float weights[16], cutoff[16], inverse[16];
  float total;
};
static_assert(sizeof(TreeSetTgm) <= 4 * 64 * sizeof(float));

template <uint MAX_N>
METAL_FUNC void route_tree_set(
    MoeCtx ctx,
    device BatchSync& sync,
    device atomic_uint* prefetch_experts,
    uint sg,
    uint lane
) {
  const uint tid = sg * 32 + lane;
  const auto sh = ctx.sh;
  const uint k = min(sh.num_routed_active, sh.num_routed);
  auto& st = *reinterpret_cast<threadgroup TreeSetTgm*>(ctx.tgm);
  if (sg == 0) {
    float weight = lane < sh.batch ? node_weight(ctx.trie[lane]) : 0.0f;
    float total = simd_sum(weight);
    if (lane < sh.batch) {
      st.weights[lane] = total > 0 ? weight : 1.0f;
      st.cutoff[lane] = 0;
      st.inverse[lane] = 1.0f / TREE_KAPPA;
    }
    if (lane == 0)
      st.total = total > 0 ? total : float(sh.batch);
  }

  for (uint n = sg; n < sh.batch; n += 4) {
    auto norm = tree_mass(ctx.scratch->logits + n * sh.num_routed, sh.num_routed, k, lane);
    if (lane == 0)
      st.norm[n] = norm;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float values[2][MAX_N] = {};
  UZU_UNROLL(full)
  for (uint i = 0; i < 2; ++i) {
    const uint e = tid + 128 * i;
    if (e >= sh.num_routed)
      continue;
    UZU_UNROLL(full)
    for (uint n = 0; n < MAX_N; ++n) {
      if (n >= sh.batch)
        break;
      const auto norm = st.norm[n];
      values[i][n] = norm.value(ctx.scratch->logits[n * sh.num_routed + e]);
    }
  }

  float best[8] = {};
  float retained = 0;
  auto score = [&](uint i, uint) {
    float utility = 0;
    UZU_UNROLL(full)
    for (uint n = 0; n < MAX_N; ++n) {
      if (n >= sh.batch)
        break;
      float gain = max(values[i][n] - st.cutoff[n], 0.0f);
      utility = fma(st.weights[n], log2(fma(gain, st.inverse[n], 1.0f)), utility);
    }
    return utility;
  };
  uint announced = 0;
  auto add = [&](uint e) {
    if (tid == 0 && prefetch_experts)
      atomic_store_explicit(prefetch_experts + announced++, e + 1, memory_order_relaxed);
    if (tid >= sh.batch)
      return 0.0f;
    const auto norm = st.norm[tid];
    float gain = keep_top_k(best, k, norm.value(ctx.scratch->logits[tid * sh.num_routed + e]));
    retained += gain;
    st.cutoff[tid] = best[0];
    st.inverse[tid] = 1.0f / max(retained, TREE_KAPPA);
    return st.weights[tid] * gain;
  };
  const uint size = st.selected.grow<false>(sh.num_routed, k, sh.mass_floor * st.total, sg, lane, score, add);

  for (uint n = sg; n < sh.batch; n += 4) {
    st.selected.route(
        ctx.scratch->logits + n * sh.num_routed,
        ctx.slots(n),
        sh.num_routed,
        sh.num_routed_active,
        size,
        sh.weight_scale,
        lane,
        [&](uint slot, uint e) { ctx.record(n, slot, e); }
    );
  }

  threadgroup_barrier(mem_flags::mem_device);
  if (tid == 0)
    atomic_store_explicit(&sync.pairs_ready, sh.batch, memory_order_release, mem_flags::mem_device);
}

// Tree selection announces routed gate/up weights as it finds experts.
// A single token can use spare router workers for both shared projections.
// Only hints travel through the queue. All consumers still wait on pairs_ready.
METAL_FUNC void prefetch_weights(
    MoeCtx ctx,
    device BatchSync& sync,
    device atomic_uint* prefetch_experts,
    uint worker,
    uint workers,
    uint sg,
    uint lane
) {
  const uint tid = sg * 32 + lane;
  const uint first = worker * MOE_SIMDGROUPS + sg;
  const uint stride = workers * MOE_SIMDGROUPS;
  uint4 sink = 0;
  // Each SIMD group brings in one 512-byte block at a time.
  auto prefetch = [&](uint expert, bool up) {
    const device uint* data;
    uint words;
    if (ctx.sh.expert_format == MoeExpertFormat::MiraiS) {
      auto mat = up ? ctx.up_tail_biting(expert) : ctx.down_tail_biting(expert);
      data = mat.codes;
      words = (mat.in_dim / 16) * (mat.out_dim / 16) * mat.tile_words;
    } else {
      auto mat = up ? ctx.up_expert(expert) : ctx.down_expert(expert);
      data = mat.w;
      words = mat.out_dim * mat.row_u32_stride;
    }
    auto packets = reinterpret_cast<const device uint4*>(data);
    for (uint b = first; b < words / 128; b += stride)
      sink ^= load_cache_control<CachePolicy::BypassL1L2>(packets + b * 32 + lane);
  };
  for (uint s = 0; s < ctx.sh.num_shared; ++s) {
    if (!prefetch_experts)
      prefetch(s, true);
    prefetch(s, false);
  }

  auto& next = *reinterpret_cast<threadgroup uint*>(ctx.tgm);
  for (uint cursor = 0; prefetch_experts && cursor < ctx.sh.num_routed;) {
    if (tid == 0) {
      bool done = atomic_fetch_add_explicit(&sync.pairs_ready, 0u, memory_order_relaxed) >= ctx.sh.batch;
      next = done ? UINT_MAX : atomic_fetch_add_explicit(prefetch_experts + cursor, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint entry = next;
    // Finish reading before the next poll or reuse of the same scratch.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (entry == UINT_MAX)
      break;
    if (entry) {
      prefetch(ctx.sh.num_shared + entry - 1, true);
      ++cursor;
    }
  }
  // Keep the compiler from eliminating the loads.
  ctx.tgm[tid] = as_type<float>(sink.x ^ sink.y ^ sink.z ^ sink.w);
}

template <uint SIDE>
METAL_FUNC void route_matrix_batch(
    MoeCtx ctx,
    device BatchSync& sync,
    RouterSchedule rs,
    uint shared_done,
    uint worker,
    uint sg,
    uint lane
) {
  MoeShape sh = ctx.sh;
  constexpr uint TOKENS = 2 * SIDE;
  const uint expected = rs.row_groups * rs.k_splits;

  for (uint job = worker; job < rs.tiles * rs.k_splits; job += rs.workers) {
    const uint tile = job % rs.tiles, part = job / rs.tiles;
    const uint tok_tile = tile / rs.row_groups;
    const uint row = ((tile % rs.row_groups) * MOE_SIMDGROUPS + sg) * SIDE;
    if (row < sh.num_routed) {
      const uint token = tok_tile * TOKENS;
      RouterTile<SIDE> logits{sh.model_dim, sh.num_routed, row, token, min(TOKENS, sh.batch - token)};
      logits.project(ctx.input_pkts, ctx.router_weight_pkts(), part, rs.k_splits, lane);
      auto bias = sh.has_bias && part == 0 ? ctx.w->router_bias : nullptr;
      logits.store(ctx.scratch->logits + part * sh.batch * sh.num_routed, bias, lane);
    }
    // Publish once per group, including a partially filled final group.
    threadgroup_barrier(mem_flags::mem_device);
    if (sg == 0 && lane == 0)
      grid_publish(ctx.arrivals + tok_tile * 16);
  }

  uint groups = div_ceil(sh.batch, 4u), groups_per_tile = TOKENS / 4;
  if (sh.has_tree_set) {
    device atomic_uint* prefetch_experts = ctx.arrivals - 256u;
    const uint selector = min(rs.tiles * rs.k_splits + shared_done, rs.workers - 1u);
    if (worker == selector) {
      for (uint token = sg; token < sh.batch; token += MOE_SIMDGROUPS)
        ctx.route_shared(token, lane);
      for (uint tt = 0u; tt < rs.token_tiles; ++tt)
        grid_wait(ctx.arrivals + tt * 16u, expected, sg, lane);
      if (rs.k_splits > 1) {
        // The tree selector revisits every logit, so materialize its rows once.
        for (uint t = sg; t < sh.batch; t += MOE_SIMDGROUPS) {
          const auto logits = ctx.router_row(t, rs.k_splits);
          for (uint e = lane; e < sh.num_routed; e += 32)
            logits.row[e] = logits.get(e);
        }
        threadgroup_barrier(mem_flags::mem_device);
      }
      if (sh.batch <= 8)
        route_tree_set<8>(ctx, sync, prefetch_experts, sg, lane);
      else
        route_tree_set<16>(ctx, sync, prefetch_experts, sg, lane);
    } else if (worker > selector) {
      for (uint tt = 0u; tt < rs.token_tiles; ++tt)
        grid_wait(ctx.arrivals + tt * 16u, expected, sg, lane);
      uint num_pf = rs.workers - 1u - selector;
      uint pf_id = worker - selector - 1u;
      prefetch_weights(ctx, sync, prefetch_experts, pf_id, num_pf, sg, lane);
    }
    return;
  }

  for (uint group = rs.workers - 1 - worker; group < groups; group += rs.workers) {
    uint token = group * 4 + sg;
    if (token < sh.batch)
      ctx.route_shared(token, lane);
    uint tile = group / groups_per_tile;
    grid_wait(ctx.arrivals + tile * 16, expected, sg, lane);
    if (token < sh.batch) {
      route_token(ctx, token, lane, rs.k_splits);
      simdgroup_barrier(mem_flags::mem_device);
      if (lane == 0)
        grid_publish(&sync.pairs_ready);
    }
  }
}

template <bool INT8>
METAL_FUNC void rotate_mirai_s_input(MoeCtx ctx, uint workers, uint worker, uint sg, uint lane) {
  const uint groups = ctx.sh.batch * (ctx.sh.model_dim / 128);
  const auto* src = reinterpret_cast<const device bfloat4*>(ctx.input_pkts);
  for (uint i = worker * MOE_SIMDGROUPS + sg; i < groups; i += workers * MOE_SIMDGROUPS)
    prepare_mirai_s_group(
        src,
        ctx.w->up_input_signs,
        ctx.scratch->rotated_input,
        ctx.scales(true),
        ctx.sh.model_dim,
        i,
        lane,
        INT8
    );
}

// Finalizes a 128-col H128 block once all 4 32-col GateUp strips for (chunk, h_block/128) have written up_gate_tmp.
// Returns true on the winning threadgroup (the 4th strip), which has populated hidden_output for this 128-col block.
template <bool INT8>
METAL_FUNC bool finish_mirai_s_gate_up(MoeCtx ctx, WorkChunk w, uint chunk_id, uint h_block, uint sg, uint lane) {
  const MoeShape sh = ctx.sh;
  uint h128_idx = h_block / 128u;
  uint h128_blocks = sh.hidden_dim / 128u;
  device atomic_uint* h128_base_arr = ctx.chunk_arrivals() + sh.batch * sh.num_active();
  device atomic_uint* h128_arr = h128_base_arr + chunk_id * h128_blocks + h128_idx;

  threadgroup_barrier(mem_flags::mem_device);
  threadgroup uint* won = reinterpret_cast<threadgroup uint*>(ctx.tgm);
  if (sg == 0u && lane == 0u) {
    *won = atomic_fetch_add_explicit(h128_arr, 1u, memory_order_acq_rel, mem_flags::mem_device) + 1u == 4u ? 1u : 0u;
  }
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  if (!*won)
    return false;

  uint col = h128_idx * 128u + lane * 4u;
  for (uint t = sg; t < w.chunk_m; t += 4u) {
    uint2 pair = w.token_slot(t);
    size_t row = size_t(pair.x) * sh.num_active() + pair.y;
    auto src = ctx.scratch->up_gate_tmp + row * (2u * sh.hidden_dim) + col;
    float4 u = float4(*reinterpret_cast<const coherent(device) device bfloat4*>(src));
    float4 g = float4(*reinterpret_cast<const coherent(device) device bfloat4*>(src + sh.hidden_dim));
    float4 h = activate_hidden_mirai_s_f32(u, g, sh.activation, *ctx.w, w.expert, sh.hidden_dim, col, lane);
    store_mirai_s_group(h, ctx.scratch->hidden_output, ctx.scales(false), row * h128_blocks + h128_idx, lane, INT8);
  }
  return true;
}

// Both projections read the same token/slot list. The gate/up projection
// consumes one input per token. Down consumes one hidden row per slot.
template <bool UP>
struct ExpertBlock {
  MoeCtx ctx;
  uint expert, block, sg, lane;

  METAL_FUNC bool mirai_s() const { return ctx.sh.expert_format == MoeExpertFormat::MiraiS; }
  METAL_FUNC bool uses_scratch() const { return UP != mirai_s(); }
  METAL_FUNC uint slot(uint2 p) const { return p.x * ctx.sh.num_active() + p.y; }
  METAL_FUNC uint input_row(uint2 p) const { return UP ? p.x : slot(p); }
  METAL_FUNC uint first_row() const {
    if constexpr (UP)
      return (sg / 2) * ctx.sh.hidden_dim + block + (sg % 2) * 16;
    return block + (mirai_s() ? sg * 32 : 0u);
  }
  METAL_FUNC auto input() const { return UP ? ctx.expert_input_pkts() : ctx.hidden_pkts(); }
  METAL_FUNC ExpertSlice matrix() const { return UP ? ctx.up_expert(expert) : ctx.down_expert(expert); }
  METAL_FUNC TailBitingSlice trellis() const { return UP ? ctx.up_tail_biting(expert) : ctx.down_tail_biting(expert); }

  // The two projections that need a threadgroup transform below stage
  // their results in shared memory. The others can write directly.
  template <typename T>
  METAL_FUNC void store(uint t, uint2 pair, uint col, T value) const {
    if (uses_scratch()) {
      constexpr uint width = UP ? 16 : 32;
      auto dst = ctx.tgm + (t * MOE_SIMDGROUPS + sg) * width + col;
      *reinterpret_cast<threadgroup T*>(dst) = value;
    } else {
      auto dst = UP ? ctx.scratch->up_gate_tmp : ctx.scratch->contributions;
      uint stride = UP ? 2 * ctx.sh.hidden_dim : ctx.sh.model_dim;
      store_bf16(dst + size_t(slot(pair)) * stride + first_row() + col, value);
    }
  }

  template <typename PairAt>
  METAL_FUNC void finish(uint count, PairAt pair) const {
    if (!uses_scratch())
      return;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint t = sg; t < count; t += 4) {
      uint row = slot(pair(t));
      if constexpr (UP) {
        auto up = ctx.tgm + t * 64 + lane;
        uint col = block + lane;
        auto hidden = reinterpret_cast<coherent(device) device bfloat*>(ctx.scratch->hidden_output);
        hidden[size_t(row) * ctx.sh.hidden_dim + col] = activate_hidden(
            up[0],
            up[32],
            ctx.sh.activation,
            ctx.sh.expert_format,
            *ctx.w,
            ctx.sh.hidden_dim,
            col,
            lane
        );
      } else {
        uint col = block + lane * 4;
        auto v = mirai_s_down(ctx.tgm + t * 128, ctx.w->down_output_signs, expert, ctx.sh.model_dim, col, lane);
        auto dst = ctx.scratch->contributions + size_t(row) * ctx.sh.model_dim + col;
        store_bf16(dst, v);
      }
    }
  }

  template <MetalMatmul MATMUL>
  METAL_FUNC void project(WorkChunk w) const {
    if constexpr (is_mxu(MATMUL)) {
      if (MATMUL == MetalMatmul::Mxu8x16x16 && w.chunk_m <= 8)
        mxu<1, true>(w);
      else if (ctx.sh.batch > 16 && w.chunk_m > 16)
        mxu<2>(w);
      else
        mxu<1>(w);
    } else {
      simd8(w);
    }
  }

  template <uint PANELS, bool NARROW = false>
  METAL_FUNC void mxu(WorkChunk w) const {
    auto pair = [&](uint t) { return w.token_slot(t); };
    auto index = [&](uint2 p) { return input_row(p); };
    auto emit = [&](uint t, uint col, auto v) { store(t, pair(t), col, v); };
    if (mirai_s()) {
      auto scales = ctx.scales(UP);
      project_mirai_s_nax_int8<PANELS, NARROW, CachePolicy::BypassL1L2, UP ? 1u : 2u>(
          w,
          trellis(),
          input(),
          scales,
          first_row(),
          lane,
          index,
          emit
      );
    } else {
      const auto& sh = ctx.sh;
      project_nax<PANELS, NARROW>(w, matrix(), input(), first_row(), lane, index, emit, sh.batch, sh.stream_scales);
    }
    finish(w.chunk_m, pair);
  }

  METAL_FUNC void simd8(WorkChunk w) const {
    const uint rows_per_tile = mirai_s() ? 16u : 8u;
    for (uint start = 0; start < w.chunk_m; start += rows_per_tile) {
      uint count = min(rows_per_tile, w.chunk_m - start);
      auto pair = [&](uint t) { return w.token_slot(start + t); };
      auto index = [&](uint2 p) { return input_row(p); };
      auto emit = [&](uint t, uint2 p, uint col, auto v) { store(t, p, col, v); };
      if (mirai_s()) {
        constexpr uint rows = UP ? 1u : 2u;
        if (w.chunk_m <= 8)
          project_mirai_s_simd<rows, 1>(w, trellis(), input(), first_row(), start, count, lane, index, emit);
        else
          project_mirai_s_simd<rows, 2>(w, trellis(), input(), first_row(), start, count, lane, index, emit);
      } else {
        project_simd8(w, matrix(), input(), first_row(), start, count, lane, index, emit);
      }
      finish(count, pair);
      if (uses_scratch() && start + rows_per_tile < w.chunk_m)
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
};

METAL_FUNC void route_small_batch(MoeCtx ctx, device BatchSync& sync, uint workers, uint worker, uint sg, uint lane) {
  MoeShape sh = ctx.sh;
  uint rows = sh.num_routed;
  uint routed_groups = div_ceil(rows, 4u);
  uint row_groups = min(workers, routed_groups + (sh.has_shared_gate ? 1u : 0u));
  if (worker >= row_groups) {
    if (sh.batch == 1 && sh.num_shared && sh.expert_format != MoeExpertFormat::MiraiS)
      prefetch_weights(ctx, sync, nullptr, worker - row_groups, workers - row_groups, sg, lane);
    return;
  }
  uint first = worker * 4u + sg;
  for (uint expert = first; expert < rows; expert += workers * 4u) {
    float sum[4];
    float bias = sh.has_bias && lane == 0 ? float(ctx.w->router_bias[expert]) : 0.0f;
    UZU_UNROLL(full)
    for (uint t = 0; t < sh.batch; ++t)
      sum[t] = bias;
    UZU_UNROLL(8)
    for (uint k = 0; k < sh.model_dim; k += 256) {
      uint packets = min(256u, sh.model_dim - k) / 8;
      if (sh.model_dim % 256 == 0 || lane < packets) {
        auto ptr = ctx.router_weight_pkts() + (k / 8) * rows + expert * packets + lane;
        uint4 w = sh.batch == 1 ? load_cache_control<CachePolicy::BypassL1L2>(ptr)
                                : load_cache_control<CachePolicy::Cached>(ptr);
        UZU_UNROLL(full)
        for (uint t = 0; t < sh.batch; ++t) {
          auto x = ctx.input_pkts + t * (sh.model_dim / 8) + k / 8 + lane;
          sum[t] += dot_packet(*x, w);
        }
      }
    }
    UZU_UNROLL(full)
    for (uint t = 0; t < sh.batch; ++t) {
      float value = simd_sum(sum[t]);
      if (lane == 0)
        ctx.scratch->logits[t * sh.num_routed + expert] = value;
    }
  }
  if (worker == routed_groups % row_groups && sg < sh.batch)
    ctx.route_shared(sg, lane);

  threadgroup_barrier(mem_flags::mem_device);
  if (sh.has_tree_set) {
    if (sg == 0u && lane == 0u) {
      bool last =
          atomic_fetch_add_explicit(ctx.arrivals, 1u, memory_order_acq_rel, mem_flags::mem_device) + 1u == row_groups;
      ctx.tgm[0] = as_type<float>(uint(last));
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    bool is_last = as_type<uint>(ctx.tgm[0]) != 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (is_last) {
      route_tree_set<8>(ctx, sync, nullptr, sg, lane);
    }
    return;
  }
  if (sg < sh.batch && last_producer(ctx.arrivals + sg * 16, row_groups, lane)) {
    route_token(ctx, sg, lane);
    simdgroup_barrier(mem_flags::mem_device);
    if (lane == 0)
      grid_publish(&sync.pairs_ready);
  }
}

template <MetalMatmul MATMUL>
METAL_FUNC void run_down_projection(MoeCtx ctx, device BatchSync& sync, ProjectionGrid grid, uint chunks) {
  const MoeShape sh = ctx.sh;
  const bool tg_work = sh.expert_format == MoeExpertFormat::MiraiS;
  const uint tile_rows = tg_work ? 128u : 16u;
  // Adjacent 16-row tiles share a scale cache line and one queue claim.
  const bool pair = sh.stream_scales || (sh.batch == 1 && MATMUL == MetalMatmul::Mxu8x16x16);
  const uint block_rows = !tg_work && pair ? 32u : tile_rows;
  const uint blocks = sh.model_dim / block_rows;
  grid.run(&sync.down_queue, 0, chunks * blocks, tg_work, [&](uint b) {
    WorkChunk w = decode_work_chunk(b, blocks, ctx);
    auto count = ctx.chunk_arrivals() + b / blocks;
    if (tg_work)
      grid_wait(count, sh.hidden_ready_blocks(), grid.sg, grid.lane);
    else
      simd_wait(count, sh.hidden_ready_blocks(), grid.lane);
    for (uint offset = 0; offset < block_rows; offset += tile_rows) {
      uint row = w.block_idx * block_rows + offset;
      ExpertBlock<false>{ctx, w.expert, row, grid.sg, grid.lane}.project<MATMUL>(w);
    }
  });
}

// Router weights use 256-column stripes. MXU devices read the 16-row
// MiraiM and NVFP4 weight tiles produced by MoePrepareExperts.
template <uzu::matmul::MetalMatmul MATMUL>
VARIANTS(
    MATMUL,
    MetalMatmul::SimdMat8x8x8,
    MetalMatmul::Mxu16x16x16,
    MetalMatmul::Mxu8x16x16
)
PERSISTENT
KERNEL(MoeMega)(
    const device bfloat* input,
    const constant uzu::moe::MoeWeights& weights,
    const device MoeTailBitingExpert* tb_up OPTIONAL(expert_format == MoeExpertFormat::MiraiS),
    const device MoeTailBitingExpert* tb_down OPTIONAL(expert_format == MoeExpertFormat::MiraiS),
    const device uzu::trie::TrieNode* trie OPTIONAL(has_tree_set),
    const constant uzu::moe::MoeScratch& scratch,
    device atomic_uint* counters,
    const uint batch_dim SPECIALIZE,
    const uint model_dim SPECIALIZE,
    const uint hidden_dim SPECIALIZE,
    const uint num_shared_experts SPECIALIZE,
    const uint num_routed_total_experts SPECIALIZE,
    const uint num_routed_active_experts SPECIALIZE,
    const bool has_shared_gate SPECIALIZE,
    const bool has_router_bias SPECIALIZE,
    const uzu::moe::MoeExpertFormat expert_format SPECIALIZE,
    const uzu::moe::MoeRoutingMode routing_mode SPECIALIZE,
    const float weight_scale SPECIALIZE,
    const ActivationType act_type SPECIALIZE,
    const float alpha SPECIALIZE,
    const float gate_min SPECIALIZE,
    const float gate_max SPECIALIZE,
    const float up_min SPECIALIZE,
    const float up_max SPECIALIZE,
    const bool has_gate_soft_cap SPECIALIZE,
    const float gate_soft_cap SPECIALIZE,
    const bool has_up_soft_cap SPECIALIZE,
    const float up_soft_cap SPECIALIZE,
    const uint workers AUTOSPECIALIZE(4 * context.gpu_core_count),
    const uint router_parts SPECIALIZE,
    const bool has_tree_set SPECIALIZE,
    const float mass_floor SPECIALIZE,
    threadgroup float* tgm THREADGROUP(MATMUL.moe_tgm_floats(batch_dim, expert_format)),
    uint worker GROUPS(workers),
    uint lane THREADS(METAL_SIMD_SIZE),
    uint simdgroup THREADS(MOE_SIMDGROUPS)
) {
  constexpr uint MATRIX_SIDE = matrix_side(MATMUL);
  // Per-expert token counts, optional prefetch queue, then cache-line-aligned arrivals.
  const size_t count_words = (num_routed_total_experts + 1 + 15) / 16 * 16;
  const size_t prefetch_words = has_tree_set ? 256u : 0u;
  device atomic_uint* arrivals = counters + count_words + prefetch_words;
  // A 16-row tile uses half a scale line. Keep the other half cached on
  // small grids. Larger wide MXU grids stream adjacent down tiles in pairs.
  const bool stream_scales = MATMUL == MetalMatmul::Mxu16x16x16 && expert_format == MoeExpertFormat::MiraiM &&
                             workers >= 64 && batch_dim > 1 && batch_dim <= 8;
  MoeCtx ctx{
      reinterpret_cast<const device uint4*>(input),
      &weights,
      tb_up,
      tb_down,
      trie,
      &scratch,
      arrivals,
      counters,
      tgm,
      MoeShape{
          batch_dim,
          model_dim,
          hidden_dim,
          num_shared_experts,
          num_routed_total_experts,
          num_routed_active_experts,
          has_shared_gate,
          has_router_bias,
          has_tree_set,
          stream_scales,
          expert_format,
          routing_mode,
          weight_scale,
          mass_floor,
          {act_type,
           alpha,
           gate_min,
           gate_max,
           up_min,
           up_max,
           has_gate_soft_cap,
           gate_soft_cap,
           has_up_soft_cap,
           up_soft_cap}
      }
  };
  const bool scalar_router = batch_dim <= 4 && router_parts == 1;
  uint row_groups = div_ceil(num_routed_total_experts, MOE_SIMDGROUPS * MATRIX_SIDE);
  uint token_tiles = div_ceil(batch_dim, 2u * MATRIX_SIDE);
  uint tiles = scalar_router ? div_ceil(num_routed_total_experts, MOE_SIMDGROUPS) + uint(has_shared_gate)
                             : row_groups * token_tiles;
  RouterSchedule rs{workers, row_groups, token_tiles, tiles, router_parts};
  auto& sync = *reinterpret_cast<device BatchSync*>(arrivals + batch_dim * 16);
  // The scalar router can leave the last workers to project the shared
  // experts. The matrix router fills its idle tiles, reserving selectors.
  const uint shared_blocks = num_shared_experts * ctx.sh.hidden_blocks();
  const uint selectors = div_ceil(batch_dim, MOE_SIMDGROUPS);
  const uint idle = workers - min(workers, tiles * router_parts + selectors);
  const bool overlap = batch_dim == 1 ? expert_format == MoeExpertFormat::MiraiS && workers >= 2 * shared_blocks
                                      : MATMUL == MetalMatmul::Mxu16x16x16 && workers >= tiles + shared_blocks;
  const uint shared_done = scalar_router ? (overlap ? shared_blocks : 0u) : min(idle, shared_blocks);
  const uint shared_start = scalar_router ? workers - shared_done : tiles * router_parts;
  const uint rotate_workers = min(workers, div_ceil(batch_dim * (model_dim / 128u), MOE_SIMDGROUPS));
  if (expert_format == MoeExpertFormat::MiraiS && worker < rotate_workers) {
    rotate_mirai_s_input<is_mxu(MATMUL)>(ctx, rotate_workers, worker, simdgroup, lane);
    threadgroup_barrier(mem_flags::mem_device);
    if (simdgroup == 0 && lane == 0)
      grid_publish(&sync.input_ready);
  }
  const uint blocks = ctx.sh.hidden_blocks();
  auto gate_up = [&](uint b) {
    WorkChunk w = decode_work_chunk(b, blocks, ctx);
    const uint chunk = b / blocks;
    uint h_block = w.block_idx * 32u;
    ExpertBlock<true>{ctx, w.expert, h_block, simdgroup, lane}.project<MATMUL>(w);
    bool ready_to_publish = true;
    if (expert_format == MoeExpertFormat::MiraiS)
      ready_to_publish = finish_mirai_s_gate_up<is_mxu(MATMUL)>(ctx, w, chunk, h_block, simdgroup, lane);
    if (ready_to_publish) {
      threadgroup_barrier(mem_flags::mem_device);
      if (simdgroup == 0 && lane == 0)
        grid_publish(ctx.chunk_arrivals() + chunk);
    }
  };
  if (worker >= shared_start && worker < shared_start + shared_done) {
    if (expert_format == MoeExpertFormat::MiraiS)
      grid_wait(&sync.input_ready, rotate_workers, simdgroup, lane);
    gate_up(worker - shared_start);
  } else if (scalar_router) {
    route_small_batch(ctx, sync, shared_start, worker, simdgroup, lane);
  } else {
    route_matrix_batch<MATRIX_SIDE>(ctx, sync, rs, shared_done, worker, simdgroup, lane);
  }
  grid_wait(&sync.pairs_ready, batch_dim, simdgroup, lane);
  if (expert_format == MoeExpertFormat::MiraiS)
    grid_wait(&sync.input_ready, rotate_workers, simdgroup, lane);

  const uint chunks = num_shared_experts + ctx.routed_chunks();
  const uint end = chunks * blocks;
  ProjectionGrid grid{workers, worker, simdgroup, lane, ctx.tgm};
  grid.run(&sync.gate_up_queue, shared_done, end, true, gate_up);

  // When a single wave covers gate/up, let idle workers start on the
  // earliest shared down blocks while the routed ones finish.
  const uint busy = end - shared_done;
  if (batch_dim == 1 && busy < workers)
    grid.worker = (worker + workers - busy) % workers;

  run_down_projection<MATMUL>(ctx, sync, grid, chunks);
}
