#include "../common/mega.h"
#include "moe_common.h"

#define MOE_SIMDGROUPS 4

using uzu::moe::MoeMatmul;

constexpr bool is_mxu(MoeMatmul matmul) {
  switch (matmul) {
  case MoeMatmul::Mxu16x16x16:
  case MoeMatmul::Mxu8x16x16:
    return true;
  case MoeMatmul::Simd:
  case MoeMatmul::SimdMat8x8x8:
    return false;
  }
}

constexpr uint matrix_side(MoeMatmul matmul) { return is_mxu(matmul) ? 16u : 8u; }

struct MoeShape {
  uint batch, model_dim, hidden_dim, num_shared, num_routed, num_routed_active;
  bool has_shared_gate, has_bias, group_routes, tiled_weights;
  MoeExpertFormat expert_format;
  uzu::moe::MoeRoutingMode routing_mode;
  float weight_scale;
  ExpertActivation activation;

  METAL_FUNC uint num_active() const { return num_shared + num_routed_active; }
  METAL_FUNC uint hidden_blocks() const { return hidden_dim / 32u; }
  METAL_FUNC uint hidden_ready_blocks() const {
    return expert_format == MoeExpertFormat::MiraiS ? (hidden_dim / 128u) : (hidden_dim / 32u);
  }
  METAL_FUNC uint down_block_width() const { return expert_format == MoeExpertFormat::MiraiS ? 128u : 32u; }
};

struct RouterSchedule {
  uint workers, row_tiles, token_tiles, tiles, k_splits;
};

struct MoeCtx {
  const device uint4* input_pkts;
  const constant uzu::moe::MoeWeights* w;
  const device MoeTailBitingExpert* tb_up;
  const device MoeTailBitingExpert* tb_down;
  device atomic_float* logits;
  device atomic_uint* arrivals;
  device atomic_uint* expert_counts;
  coherent(device) device uint* routed_work;
  coherent(device) device uint* grouped_pairs;
  coherent(device) device uint* expert_ids;
  coherent(device) device float* expert_scores;
  coherent(device) device bfloat* hidden_output;
  coherent(device) device uchar* rotated_input;
  coherent(device) device float2* input_scales;
  coherent(device) device float2* hidden_scales;
  coherent(device) device bfloat* up_gate_tmp;
  device atomic_float* down_accum;
  device bfloat* output;
  threadgroup float* tgm;
  MoeShape sh;

  METAL_FUNC const device uint4* router_weight_pkts() const {
    return reinterpret_cast<const device uint4*>(w->router_weights);
  }

  METAL_FUNC const coherent(device) device uint4* expert_input_pkts() const {
    return sh.expert_format == MoeExpertFormat::MiraiS
               ? reinterpret_cast<const coherent(device) device uint4*>(rotated_input)
               : reinterpret_cast<const coherent(device) device uint4*>(input_pkts);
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

  METAL_FUNC device atomic_uint* active_expert_count() const { return expert_counts + sh.num_routed; }

  METAL_FUNC coherent(device) device uint* active_experts() const { return routed_work; }

  METAL_FUNC uint routed_chunks() const {
    if (!sh.group_routes)
      return sh.batch * sh.num_routed_active;
    return atomic_load_explicit(active_expert_count(), memory_order_relaxed);
  }

  METAL_FUNC const coherent(device) device uint4* hidden_pkts() const {
    return reinterpret_cast<const coherent(device) device uint4*>(hidden_output);
  }
};

struct BatchSync {
  alignas(64) atomic_uint pairs_ready;
  alignas(64) atomic_uint hidden_ready;
  alignas(64) atomic_uint output_ready;
  alignas(64) atomic_uint gate_up_queue;
  alignas(64) atomic_uint down_queue;
  alignas(64) atomic_uint accum_cleared;
};
static_assert(sizeof(BatchSync) == 6 * 64);

// MoeMega only runs for batch <= 32, so each shared or routed expert fits in a single <= 32-token chunk.
METAL_FUNC WorkChunk decode_shared_work(uint idx, uint blocks_per_chunk, uint batch) {
  uint expert = idx / blocks_per_chunk;
  return WorkChunk{expert, idx % blocks_per_chunk, expert, batch, false};
}

METAL_FUNC WorkChunk decode_work_chunk(uint b, uint blocks_per_chunk, MoeCtx ctx) {
  uint shared_blocks = ctx.sh.num_shared * blocks_per_chunk;
  if (b < shared_blocks)
    return decode_shared_work(b, blocks_per_chunk, ctx.sh.batch);

  uint index = (b - shared_blocks) / blocks_per_chunk;
  if (!ctx.sh.group_routes) {
    uint token = index / ctx.sh.num_routed_active, slot = ctx.sh.num_shared + index % ctx.sh.num_routed_active;
    return WorkChunk{
        ctx.expert_ids[token * ctx.sh.num_active() + slot],
        b % blocks_per_chunk,
        (token << 8) | slot,
        1,
        false
    };
  }

  uint e = ctx.active_experts()[index];
  uint count = atomic_load_explicit(ctx.expert_counts + e, memory_order_relaxed);
  return WorkChunk{ctx.sh.num_shared + e, b % blocks_per_chunk, e * ctx.sh.batch, count, true};
}

template <typename F>
METAL_FUNC void for_each_expert_block(
    MoeCtx ctx,
    uint blocks,
    uint begin,
    device atomic_uint* queue,
    uint workers,
    uint worker,
    uint sg,
    uint lane,
    F f
) {
  uint chunks = ctx.sh.num_shared + ctx.routed_chunks();
  uint end = chunks * blocks;
  if (begin >= end)
    return;
  uint total = end - begin;
  uint step = total >= workers * 32u ? min(blocks, 4u) : 1u;
  for_each_work(
      begin,
      end,
      workers,
      worker,
      step,
      [&] { return steal_threadgroup_work(queue, reinterpret_cast<threadgroup uint*>(ctx.tgm), step, sg, lane); },
      [&](uint b, bool first) {
        if (!first)
          threadgroup_barrier(mem_flags::mem_threadgroup);
        f(decode_work_chunk(b, blocks, ctx));
      }
  );
}

METAL_FUNC void write_router_logit(MoeCtx ctx, uint expert, uint token, float value, bool accumulate) {
  uint index = token * ctx.sh.num_routed + expert;
  if (accumulate)
    atomic_fetch_add_explicit(ctx.logits + index, value, memory_order_relaxed);
  else
    atomic_store_explicit(ctx.logits + index, value, memory_order_relaxed);
}

METAL_FUNC float shared_gate_logit(MoeCtx ctx, uint token, uint lane) {
  return shared_gate_logit(ctx.input_pkts + size_t(token) * (ctx.sh.model_dim / 8), *ctx.w, ctx.sh.model_dim, lane);
}

METAL_FUNC void record_routed_pair(MoeCtx ctx, uint token, uint slot, uint expert) {
  if (!ctx.sh.group_routes)
    return;
  uint pos = atomic_fetch_add_explicit(ctx.expert_counts + expert, 1u, memory_order_relaxed);
  ctx.grouped_pairs[expert * ctx.sh.batch + pos] = (token << 8) | slot;
  if (pos == 0) {
    uint index = atomic_fetch_add_explicit(ctx.active_expert_count(), 1u, memory_order_relaxed);
    ctx.active_experts()[index] = expert;
  }
}

METAL_FUNC void route_token(MoeCtx ctx, uint token, uint lane, const threadgroup uint* allowed = nullptr) {
  auto ids = ctx.expert_ids + token * ctx.sh.num_active();
  auto scores = ctx.expert_scores + token * ctx.sh.num_active();
  if (ctx.sh.num_shared > 0 && !ctx.sh.has_shared_gate) {
    SPECIALIZED_STRIDED_FOR(uint, s, lane, 32u, ctx.sh.num_shared) {
      ids[s] = s;
      scores[s] = 1.0f;
    }
  }

  MoeRouter router{
      ctx.sh.num_shared,
      ctx.sh.num_routed,
      ctx.sh.num_routed_active,
      ctx.sh.routing_mode,
      ctx.sh.weight_scale,
      ctx.w->expert_bias
  };
  router.select(
      ctx.logits + token * ctx.sh.num_routed,
      ids,
      scores,
      lane,
      [&](uint slot, uint expert) { record_routed_pair(ctx, token, slot, expert); },
      allowed
  );
}

METAL_FUNC void write_shared_gate_scores(MoeCtx ctx, uint token, uint lane) {
  float shared_score = sigmoid(shared_gate_logit(ctx, token, lane));
  auto ids = ctx.expert_ids + token * ctx.sh.num_active();
  auto scores = ctx.expert_scores + token * ctx.sh.num_active();
  SPECIALIZED_STRIDED_FOR(uint, s, lane, 32u, ctx.sh.num_shared) {
    ids[s] = s;
    scores[s] = shared_score;
  }
}

// The expert rule for verifying a speculation tree: the rows of the batch are tree nodes, `node_weights[n]` is the
// probability that node n is accepted (1 at the root, 0 at padding rows). One threadgroup chooses a single set S of
// routed experts for the whole batch, and every row then routes to its top-k inside S (to all of S when S holds fewer
// than k), so the pass reads only the experts of S.
//
// The value of expert e at node n is its softmax weight relative to the node's own top-k, v[n][e] = exp(s[n][e] - L[n])
// with L[n] = log of the sum of exp(s[n][j]) over the node's own top-k, and what node n keeps, K[n], is the sum of its
// k largest values inside S. S grows greedily from empty: each step adds the expert with the largest gain
// sum_n w[n] g(max(v[n][e] - theta[n], 0), K[n]), where theta[n] is the k-th largest value of node n inside S (0 while
// it holds fewer) and g(x, K) = x, or with `log_gain` ln(1 + x / max(K, TREE_SET_KEPT_FLOOR)): a node worth the
// logarithm of what it keeps, so a share lost costs more the more the node has lost already. Ties go to the smaller
// expert index. Before each addition S stops if it holds `max_set` experts, or if it holds `min_size`, the best gain is
// below `threshold` and the nodes keep `mass_floor` of their weighted mixtures, sum_n w[n] K[n] >= mass_floor
// sum_n w[n]; the floor is capped at what the nodes keep with all their own experts, the same sum over their own
// values, so a floor of 1 ends at the union of the weighted nodes' own top-k whatever the rounding. The threshold rule
// is min_size k, no floor, linear gains; the mass-floor rule is min_size 1, no threshold, logarithmic gains. Every sum
// runs over the nodes (or a node's kept values, ascending) in order, in float32, as in the CPU reference.
//
// Each thread owns two experts and keeps their values at every node in registers; a step costs two threadgroup
// barriers: one to find the winner, one to publish the nodes' updated thresholds and kept shares. The rows' own top-k
// found while normalizing are kept, so a row whose own experts all stay in S is routed without another search.
//
// Choosing the set takes the time the other threadgroups would spend waiting for the routes with the memory bus idle.
// Instead they read, into the system cache, the gate-up weights of experts announced in `scratch`
// (`prefetch_tree_set`), so the choice runs while bytes that must be read anyway are read. Experts certain to end in S
// are announced before the greedy set starts, by either of two bounds (a cap that stops S first only wastes a read):
// - S stops only on a gain below the threshold. An own expert of node n with value v and v - v' >= tau / w[n] (with
//   logarithmic gains exp(tau / w[n]) - 1), v' the node's largest value outside its own top-k, cannot be left out:
//   leaving it out needs k experts above v - tau / w[n] (resp. its log counterpart) in S, and only its k - 1 other own
//   experts can be;
// - S stops only at the floor. Without expert e, a node n with e among its own top-k keeps at most
//   1 - (v[n][e] - v'[n]) (v'[n] is its best stand-in), so S holds e whenever
//   sum_{n: e own} w[n] (v[n][e] - v'[n]) > (1 - mass_floor) sum_n w[n].
// The greedy announces the rest as it takes them. When only counting, the rows' own experts are announced, as the
// routes read them. Another threadgroup writes the shared expert's gate scores.
constant constexpr uint TREE_SET_MAX_ROWS = 16;
constant constexpr uint TREE_SET_MAX_K = 8;
constant constexpr uint TREE_SET_MAX_PICKS = 128;
constant constexpr uint TREE_SET_UNWRITTEN = 0xffffffffu;
// The least kept share the gain divides by (`TREE_SET_KEPT_FLOOR` in Rust): a node that keeps nothing yet counts as
// keeping this much, so its first expert's gain is large but finite.
constant constexpr float TREE_SET_KEPT_FLOOR = 1e-3f;
// One threadgroup in this many reads the announced experts ahead: every second one leaves the rule room in the memory
// system (M5 Pro, batch 8: +1.6 us against +2.0 us with every threadgroup and +3.0 us with every fourth).
constant constexpr uint TREE_SET_PREFETCH_STRIDE = 2;

// ln(1 + x) for x >= 0 as the CPU reference computes it (`tree_set_log1p`): a series below 1/16, where 1 + x would lose
// the low bits of x, and the plain logarithm above.
METAL_FUNC float tree_set_log1p(float x) {
  if (x < 0.0625f)
    return x * (1.0f - x * (0.5f - x * (1.0f / 3.0f - x * (0.25f - x * (0.2f - x * (1.0f / 6.0f))))));
  return log(1.0f + x);
}

struct TreeSet {
  const device float* node_weights;
  // Summed over passes: set size, union of the rows' own top-k, distinct experts the rows were routed to, passes.
  device atomic_uint* stats;
  // Per dispatch: [0] slots taken (zeroed), [32..] announced experts in slot order (`TREE_SET_UNWRITTEN` until written).
  device atomic_uint* scratch;
  float threshold;
  float mass_floor;
  uint min_size;
  uint max_set;
  // Specialization constants: the dispatch of each rule compiles only its own steps.
  bool log_gain;
  bool floor;
  bool apply;

  METAL_FUNC device atomic_uint* taken_slots() const { return scratch; }
  METAL_FUNC device atomic_uint* picks() const { return scratch + 32; }

  // Announces `expert` once per dispatch; `announced` is the rule threadgroup's bit per expert.
  METAL_FUNC void announce(threadgroup atomic_uint* announced, uint expert) const {
    uint bit = 1u << (expert % 32);
    if ((atomic_fetch_or_explicit(announced + expert / 32, bit, memory_order_relaxed) & bit) != 0)
      return;
    uint slot = atomic_fetch_add_explicit(taken_slots(), 1u, memory_order_relaxed);
    if (slot < TREE_SET_MAX_PICKS)
      atomic_store_explicit(picks() + slot, expert, memory_order_relaxed);
  }
};

METAL_FUNC void route_tree_set(MoeCtx ctx, device BatchSync& sync, RouterSchedule rs, TreeSet ts, uint sg, uint lane) {
  static_assert(MOE_SIMDGROUPS * 32 * 2 >= 256, "two experts per thread cover 256 routed experts");
  static_assert(TREE_SET_MAX_ROWS <= 32, "the nodes' threads are lanes of SIMD group 0");
  constexpr uint R = TREE_SET_MAX_ROWS;
  constexpr uint K = TREE_SET_MAX_K;
  constexpr uint NONE = 0xffffffffu;
  const MoeShape sh = ctx.sh;
  const uint N = sh.batch;
  const uint k = sh.num_routed_active;
  // Threadgroup memory: 34 N + 29 words, within the kernel's 64 * max(N, 4).
  threadgroup float* norm = ctx.tgm;
  threadgroup float* weight = norm + N;
  threadgroup float* theta = weight + N;
  threadgroup float* kept_share = theta + N;
  threadgroup float* inverse_kept = kept_share + N;
  threadgroup float* stand_in = inverse_kept + N;
  threadgroup float* candidates = stand_in + N;
  threadgroup float* own_logits = candidates + MOE_SIMDGROUPS * N;
  threadgroup uint* own_ids = reinterpret_cast<threadgroup uint*>(own_logits + K * N);
  threadgroup float* own_values = reinterpret_cast<threadgroup float*>(own_ids + K * N);
  threadgroup float* best_gains = own_values + K * N;
  threadgroup uint* best_experts = reinterpret_cast<threadgroup uint*>(best_gains + MOE_SIMDGROUPS);
  threadgroup uint* mask = best_experts + MOE_SIMDGROUPS;
  threadgroup uint* owned_counts = mask + 2 * MOE_SIMDGROUPS;
  threadgroup float* floor_mass = reinterpret_cast<threadgroup float*>(owned_counts + MOE_SIMDGROUPS);
  threadgroup atomic_uint* announced = reinterpret_cast<threadgroup atomic_uint*>(floor_mass + 1);
  const uint tid = sg * 32 + lane;

  if (tid < 2 * MOE_SIMDGROUPS)
    atomic_store_explicit(announced + tid, 0u, memory_order_relaxed);
  if (sg == 0 && lane == 0) {
    uint expected = rs.row_tiles * rs.k_splits;
    for (uint tile = 0; tile < rs.token_tiles; ++tile) {
      while (atomic_load_explicit(ctx.arrivals + tile * 16, memory_order_relaxed) != expected) {
      }
    }
    atomic_thread_fence(mem_flags::mem_device, memory_order_acquire, thread_scope_device);
  }
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

  // Per node: its own top-k (ids and logits, by rank), L[n] and the value of its best expert outside them.
  for (uint n = sg; n < N; n += MOE_SIMDGROUPS) {
    device atomic_float* logits = ctx.logits + n * sh.num_routed;
    float held[8];
    UZU_UNROLL(full)
    for (uint i = 0; i < 8; ++i) {
      uint e = i * 32 + lane;
      held[i] = e < sh.num_routed ? atomic_load_explicit(logits + e, memory_order_relaxed) : -INFINITY;
    }
    float top = -INFINITY, sum = 0.0f, outside = -INFINITY;
    uint own = 0;
    float own_logit = -INFINITY;
    // Ranks 0 .. k - 1 are the node's own experts (lane `rank` keeps one); rank k is its best expert outside them.
    for (uint rank = 0; rank <= k; ++rank) {
      Logit best = Logit::LOWEST;
      UZU_UNROLL(full)
      for (uint i = 0; i < 8; ++i)
        best = held[i] > best.value ? Logit{held[i], i * 32 + lane} : best;
      Logit winner = SimdReduceMaxLogit::simd_reduce(best);
      if (rank == k) {
        outside = winner.value;
        break;
      }
      UZU_UNROLL(full)
      for (uint i = 0; i < 8; ++i)
        held[i] = i * 32 + lane == winner.index ? -INFINITY : held[i];
      top = rank == 0 ? winner.value : top;
      sum += exp(winner.value - top);
      own = lane == rank ? winner.index : own;
      own_logit = lane == rank ? winner.value : own_logit;
    }
    float log_norm = top + log(sum);
    if (lane < k) {
      own_ids[n * K + lane] = own;
      own_logits[n * K + lane] = own_logit;
      // Counting only: the routes read every own expert. Choosing: the own experts the threshold keeps in S.
      float node_weight = ts.node_weights[n];
      float slack = ts.threshold / node_weight;
      slack = ts.log_gain ? exp(slack) - 1.0f : slack;
      bool certain = node_weight > 0.0f && exp(own_logit - log_norm) - exp(outside - log_norm) >= slack;
      if (!ts.apply || certain)
        ts.announce(announced, own);
    }
    if (lane == 0) {
      norm[n] = log_norm;
      stand_in[n] = exp(outside - log_norm);
    }
  }
  if (tid < N) {
    weight[tid] = ts.node_weights[tid];
    theta[tid] = 0.0f;
    inverse_kept[tid] = 1.0f / TREE_SET_KEPT_FLOOR;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint e0 = tid, e1 = tid + MOE_SIMDGROUPS * 32;
  const bool present0 = e0 < sh.num_routed, present1 = e1 < sh.num_routed;
  float v0[R], v1[R];
  bool own0 = false, own1 = false;
  // The nodes' summed weight and, per expert, the least the nodes lose without it (see the comment of the rule).
  float total = 0.0f, need0 = 0.0f, need1 = 0.0f;
  UZU_UNROLL(full)
  for (uint n = 0; n < R; ++n) {
    v0[n] = 0.0f;
    v1[n] = 0.0f;
    if (n < N) {
      device atomic_float* logits = ctx.logits + n * sh.num_routed;
      float s0 = present0 ? atomic_load_explicit(logits + e0, memory_order_relaxed) : -INFINITY;
      float s1 = present1 ? atomic_load_explicit(logits + e1, memory_order_relaxed) : -INFINITY;
      v0[n] = exp(s0 - norm[n]);
      v1[n] = exp(s1 - norm[n]);
      float kth = own_logits[n * K + k - 1];
      bool mine0 = present0 && s0 >= kth, mine1 = present1 && s1 >= kth;
      own0 = own0 || mine0;
      own1 = own1 || mine1;
      float w = weight[n];
      total += w;
      need0 += mine0 ? w * (v0[n] - stand_in[n]) : 0.0f;
      need1 += mine1 ? w * (v1[n] - stand_in[n]) : 0.0f;
      // The node's own values by rank, the very floats the greedy will insert (for the cap below).
      if (ts.floor) {
        UZU_UNROLL(full)
        for (uint rank = 0; rank < K; ++rank) {
          if (rank < k && mine0 && own_ids[n * K + rank] == e0)
            own_values[n * K + rank] = v0[n];
          if (rank < k && mine1 && own_ids[n * K + rank] == e1)
            own_values[n * K + rank] = v1[n];
        }
      }
    }
  }
  if (ts.floor)
    threadgroup_barrier(mem_flags::mem_threadgroup);
  // The weighted mass the set must cover: the floor's share of the weights, capped at what the nodes keep with all
  // their own experts (each node's own values summed ascending, bit for bit its kept share once they are all in S).
  if (sg == 0) {
    if (ts.floor) {
      if (lane < N) {
        float own_sum = 0.0f;
        UZU_UNROLL(full)
        for (uint i = 0; i < K; ++i) {
          uint rank = K - 1 - i;
          if (rank < k)
            own_sum += own_values[lane * K + rank];
        }
        kept_share[lane] = own_sum;
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lane == 0) {
      float full = 0.0f;
      if (ts.floor) {
        for (uint n = 0; n < N; ++n)
          full += weight[n] * kept_share[n];
      }
      *floor_mass = ts.floor ? min(ts.mass_floor * total, full) : 0.0f;
    }
    // From here on kept_share[n] is what node n keeps inside S: nothing yet.
    if (ts.floor) {
      simdgroup_barrier(mem_flags::mem_threadgroup);
      if (lane < N)
        kept_share[lane] = 0.0f;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float target = *floor_mass;
  if (ts.apply && ts.floor) {
    if (present0 && need0 > total - target)
      ts.announce(announced, e0);
    if (present1 && need1 > total - target)
      ts.announce(announced, e1);
  }

  // Thread n < N keeps node n's k largest values inside S, in ascending order; theta[n] is the first.
  float largest[K];
  UZU_UNROLL(full)
  for (uint i = 0; i < K; ++i)
    largest[i] = 0.0f;
  bool taken0 = !present0, taken1 = !present1;
  uint size = 0;
  const uint max_set = min(ts.max_set, sh.num_routed);
  // Every thread computes the same kept mass, best gain and `size`, so all of them leave at the same step.
  while (size < max_set) {
    float gain0 = 0.0f, gain1 = 0.0f;
    UZU_UNROLL(full)
    for (uint n = 0; n < R; ++n) {
      if (n < N) {
        float w = weight[n], cut = theta[n], inverse = inverse_kept[n];
        float rise0 = max(v0[n] - cut, 0.0f), rise1 = max(v1[n] - cut, 0.0f);
        gain0 += w * (ts.log_gain ? tree_set_log1p(rise0 * inverse) : rise0);
        gain1 += w * (ts.log_gain ? tree_set_log1p(rise1 * inverse) : rise1);
      }
    }
    gain0 = taken0 ? -1.0f : gain0;
    gain1 = taken1 ? -1.0f : gain1;
    bool second = gain1 > gain0;
    float gain = second ? gain1 : gain0;
    uint expert = second ? e1 : e0;
    float group_gain = simd_max(gain);
    uint group_expert = simd_min(gain == group_gain ? expert : NONE);
    if (expert == group_expert) {
      UZU_UNROLL(full)
      for (uint n = 0; n < R; ++n) {
        if (n < N)
          candidates[sg * N + n] = second ? v1[n] : v0[n];
      }
      best_gains[sg] = group_gain;
      best_experts[sg] = group_expert;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float best_gain = best_gains[0];
    uint best_expert = best_experts[0], best_group = 0;
    UZU_UNROLL(full)
    for (uint g = 1; g < MOE_SIMDGROUPS; ++g) {
      float other_gain = best_gains[g];
      uint other_expert = best_experts[g];
      bool better = other_gain > best_gain || (other_gain == best_gain && other_expert < best_expert);
      best_gain = better ? other_gain : best_gain;
      best_expert = better ? other_expert : best_expert;
      best_group = better ? g : best_group;
    }
    // The weighted kept mass, summed over the nodes in order by every thread (no extra synchronization on the way).
    float kept_mass = 0.0f;
    if (ts.floor) {
      for (uint n = 0; n < N; ++n)
        kept_mass += weight[n] * kept_share[n];
    }
    if (size >= ts.min_size && best_gain < ts.threshold && kept_mass >= target)
      break;
    taken0 = taken0 || e0 == best_expert;
    taken1 = taken1 || e1 == best_expert;
    if (ts.apply && (e0 == best_expert || e1 == best_expert))
      ts.announce(announced, best_expert);
    ++size;
    if (sg == 0) {
      if (lane < N) {
        float value = candidates[best_group * N + lane];
        // Dropping the smallest of an ascending list and inserting `value`: r[i] = max(b[i], min(b[i + 1], value)).
        float kept = 0.0f;
        UZU_UNROLL(full)
        for (uint i = 0; i < K; ++i) {
          if (i < k) {
            float next = i + 1 < k ? largest[i + 1] : INFINITY;
            largest[i] = max(largest[i], min(next, value));
          }
        }
        if (ts.floor || ts.log_gain) {
          UZU_UNROLL(full)
          for (uint i = 0; i < K; ++i) {
            if (i < k)
              kept += largest[i];
          }
        }
        theta[lane] = largest[0];
        if (ts.floor)
          kept_share[lane] = kept;
        if (ts.log_gain)
          inverse_kept[lane] = 1.0f / max(kept, TREE_SET_KEPT_FLOOR);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  uint in0 = simd_or(present0 && taken0 ? 1u << lane : 0u);
  uint in1 = simd_or(present1 && taken1 ? 1u << lane : 0u);
  uint owned = simd_sum(uint(own0) + uint(own1));
  if (lane == 0) {
    mask[sg] = in0;
    mask[MOE_SIMDGROUPS + sg] = in1;
    owned_counts[sg] = owned;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint n = sg; n < N; n += MOE_SIMDGROUPS) {
    // A row keeps its own top-k when all of it is in S (always when only counting).
    uint own = lane < k ? own_ids[n * K + lane] : 0u;
    bool kept = !ts.apply || simd_all(lane >= k || ((mask[own / 32] >> (own % 32)) & 1u) != 0u);
    if (kept) {
      auto ids = ctx.expert_ids + n * sh.num_active();
      auto scores = ctx.expert_scores + n * sh.num_active();
      if (sh.num_shared > 0 && !sh.has_shared_gate) {
        SPECIALIZED_STRIDED_FOR(uint, s, lane, 32u, sh.num_shared) {
          ids[s] = s;
          scores[s] = 1.0f;
        }
      }
      // The softmax weights of the own top-k, as `MoeRouter::select` computes them.
      float top = own_logits[n * K];
      float exp_weight = lane < k ? exp(own_logits[n * K + lane] - top) : 0.0f;
      float denom = simd_sum(exp_weight);
      if (lane < k) {
        ids[sh.num_shared + lane] = sh.num_shared + own;
        scores[sh.num_shared + lane] = (exp_weight / denom) * sh.weight_scale;
        record_routed_pair(ctx, n, sh.num_shared + lane, own);
      }
    } else {
      route_token(ctx, n, lane, mask);
    }
    simdgroup_barrier(mem_flags::mem_device);
    if (lane == 0)
      grid_publish(&sync.pairs_ready);
  }

  threadgroup_barrier(mem_flags::mem_device);
  if (tid == 0) {
    uint owned_total = 0;
    UZU_UNROLL(full)
    for (uint g = 0; g < MOE_SIMDGROUPS; ++g)
      owned_total += owned_counts[g];
    uint routed = sh.group_routes ? atomic_load_explicit(ctx.active_expert_count(), memory_order_relaxed) : 0u;
    atomic_fetch_add_explicit(ts.stats + 0, size, memory_order_relaxed);
    atomic_fetch_add_explicit(ts.stats + 1, owned_total, memory_order_relaxed);
    atomic_fetch_add_explicit(ts.stats + 2, routed, memory_order_relaxed);
    atomic_fetch_add_explicit(ts.stats + 3, 1u, memory_order_relaxed);
  }
}

// Until the routes are published (`routes_ready` reaches `routes_expected`), a SIMD group with nothing else to do
// reads its share of the gate-up weights of each expert `route_tree_set` announced, bypassing its own caches so that
// the system cache keeps them for the projections. Slots are read in order; one not yet written is polled again.
METAL_FUNC void prefetch_tree_set(
    MoeCtx ctx,
    TreeSet ts,
    device atomic_uint* routes_ready,
    uint routes_expected,
    uint prefetcher,
    uint prefetchers,
    uint sg,
    uint lane
) {
  const MoeShape sh = ctx.sh;
  const uint up_rows = 2 * sh.hidden_dim;
  uint done = 0;
  uint4 kept = uint4(0);
  // One expert at a time, checking for the routes before each: once they are out, the projections need the bus.
  while (true) {
    uint2 state = lane == 0 ? uint2(
                                  atomic_load_explicit(routes_ready, memory_order_relaxed),
                                  done < TREE_SET_MAX_PICKS
                                      ? atomic_load_explicit(ts.picks() + done, memory_order_relaxed)
                                      : TREE_SET_UNWRITTEN
                              )
                            : uint2(0);
    if (simd_broadcast_first(state.x) >= routes_expected)
      break;
    uint expert = simd_broadcast_first(state.y);
    if (expert == TREE_SET_UNWRITTEN)
      continue;
    // The expert's gate-up weights: 4-bit rows, or tail-biting trellis codes (as `tail_biting_projection`). The routed
    // experts' codes lie back to back, so an expert's run ends where the next one's begins; the last expert's end is
    // not recorded and it is not read ahead. Packets start at the 16-byte boundary at or before the run.
    const device uint4* weights;
    uint packets;
    if (sh.expert_format == MoeExpertFormat::MiraiS) {
      if (expert + 1 >= sh.num_routed) {
        ++done;
        continue;
      }
      uint begin = ctx.tb_up[sh.num_shared + expert].code_offset_words & ~3u;
      uint end = ctx.tb_up[sh.num_shared + expert + 1].code_offset_words;
      weights = reinterpret_cast<const device uint4*>(ctx.w->routed_up_weights) + begin / 4u;
      packets = (end - begin) / 4u;
    } else {
      weights = reinterpret_cast<const device uint4*>(ctx.up_expert(sh.num_shared + expert).w);
      packets = up_rows * (sh.model_dim / 2) / 16u;
    }
    for (uint block = prefetcher; block < packets / 32u; block += prefetchers)
      kept ^= load_cache_control<CachePolicy::BypassL1L2>(weights + block * 32 + lane);
    ++done;
  }
  // A load whose value is never stored is not issued.
  ctx.tgm[sg * 32 + lane] = as_type<float>(kept.x ^ kept.y ^ kept.z ^ kept.w);
}

template <uint SIDE>
METAL_FUNC void route_matrix_batch(
    MoeCtx ctx,
    device BatchSync& sync,
    RouterSchedule rs,
    uint worker,
    uint sg,
    uint lane,
    bool tree_set,
    TreeSet ts
) {
  MoeShape sh = ctx.sh;
  uint panels = sh.batch > SIDE ? 2u : 1u;
  uint row_groups = div_ceil(rs.row_tiles, 4u);
  uint expected = rs.row_tiles * rs.k_splits;
  ushort2 cell = lane_cell(lane);

  for (uint job = worker; job < rs.tiles * rs.k_splits; job += rs.workers) {
    uint tile = job % rs.tiles, part = job / rs.tiles;
    uint rt = (tile % row_groups) * 4 + sg;
    if (rt >= rs.row_tiles)
      continue;
    uint tok_tile = tile / row_groups, token = tok_tile * panels * SIDE;
    uint live = min(panels * SIDE, sh.batch - token);
    uint row = rt * SIDE;
    uint end_row = sh.num_routed;

    constexpr uint block_cols = SIDE == 16 ? 64u : 32u;
    uint blocks = div_ceil(sh.model_dim, block_cols);
    Tile<SIDE> sums[2] = {};
    for (uint block = part * blocks / rs.k_splits; block < (part + 1) * blocks / rs.k_splits; ++block) {
      uint k = block * block_cols, stripe = k / 256;
      uint packets = stripe_columns(sh.model_dim, stripe) / 8;
      auto w = [&](uint r, uint pkt) {
        uint expert = min(row + r, end_row - 1);
        return sh.model_dim % 256 == 0 || pkt < packets
                   ? load_cache_control<CachePolicy::BypassL1L2>(
                         ctx.router_weight_pkts() + stripe * 32 * sh.num_routed + expert * packets + pkt
                     )
                   : uint4(0);
      };
      auto x = [&](uint t, uint pkt) {
        uint tok = token + min(t, live - 1);
        return sh.model_dim % 256 == 0 || pkt < packets ? ctx.input_pkts[tok * (sh.model_dim / 8) + stripe * 32 + pkt]
                                                        : uint4(0);
      };
      router_mma(x, w, (k % 256) / 8 + cell.y, panels, lane, sums);
    }

    constexpr uint span = SIDE / 4;
    UZU_UNROLL(full)
    for (uint p = 0; p < 2; ++p) {
      if (p >= panels)
        break;
      UZU_UNROLL(full)
      for (uint i = 0; i < SIDE * SIDE / 32; ++i) {
        uint t = p * SIDE + cell.x + (i / span) * 8, expert = row + cell.y * span + i % span;
        if (t < live && expert < end_row) {
          float bias = sh.has_bias && part == 0 ? float(ctx.w->router_bias[expert]) : 0.0f;
          write_router_logit(ctx, expert, token + t, sums[p][i] + bias, rs.k_splits > 1);
        }
      }
    }
    simdgroup_barrier(mem_flags::mem_device);
    if (lane == 0)
      grid_publish(ctx.arrivals + tok_tile * 16);
  }

  if (tree_set) {
    // The last worker would route the first group of rows; under the rule it routes all of them. The one before it
    // writes the shared expert's gate scores of all rows and counts as one more producer of `pairs_ready`.
    if (worker == rs.workers - 1) {
      route_tree_set(ctx, sync, rs, ts, sg, lane);
    } else if (worker == rs.workers - 2 && sh.has_shared_gate) {
      for (uint token = sg; token < sh.batch; token += MOE_SIMDGROUPS)
        write_shared_gate_scores(ctx, token, lane);
      threadgroup_barrier(mem_flags::mem_device);
      if (sg == 0 && lane == 0)
        grid_publish(&sync.pairs_ready);
    }
    return;
  }

  uint groups = div_ceil(sh.batch, 4u), groups_per_tile = panels * SIDE / 4;
  for (uint group = rs.workers - 1 - worker; group < groups; group += rs.workers) {
    uint token = group * 4 + sg;
    if (sh.has_shared_gate && token < sh.batch) {
      float shared_score = sigmoid(shared_gate_logit(ctx, token, lane));
      auto ids = ctx.expert_ids + token * sh.num_active();
      auto scores = ctx.expert_scores + token * sh.num_active();
      SPECIALIZED_STRIDED_FOR(uint, s, lane, 32u, sh.num_shared) {
        ids[s] = s;
        scores[s] = shared_score;
      }
    }
    uint tile = group / groups_per_tile;
    auto arrived = ctx.arrivals + tile * 16;
    if (sg == 0 && lane == 0) {
      while (atomic_load_explicit(arrived, memory_order_relaxed) != expected) {
      }
      atomic_thread_fence(mem_flags::mem_device, memory_order_acquire, thread_scope_device);
    }
    threadgroup_barrier(mem_flags::mem_device);
    if (token < sh.batch) {
      route_token(ctx, token, lane);
      simdgroup_barrier(mem_flags::mem_device);
      if (lane == 0)
        grid_publish(&sync.pairs_ready);
    }
  }
}

METAL_FUNC device atomic_uint* hidden_blocks_done(MoeCtx ctx, WorkChunk w) {
  // The first token and slot identify the chunk even when several tokens selected the same expert.
  uint2 pair = w.token_slot(ctx.grouped_pairs, 0);
  return ctx.arrivals + ctx.sh.batch * 16 + sizeof(BatchSync) / sizeof(atomic_uint) + pair.x * ctx.sh.num_active() +
         pair.y;
}

// Narrow Apple11+ NAX projection: multiplies R*16 output rows by up to 8 tokens at 2x rate (16 cyc/op) via
// fgemm8x16x16.
template <uint R = 1, typename XPtr, typename InputRow, typename Store>
METAL_FUNC void project_nax_narrow(
    MoeCtx ctx,
    WorkChunk w,
    ExpertSlice mat,
    XPtr input,
    uint row0,
    uint lane,
    InputRow input_row,
    Store store
) {
  ushort2 cell = lane_cell(lane);
  auto pair = w.token_slot(ctx.grouped_pairs, min(uint(cell.x), w.chunk_m - 1));
  uint input_base = input_row(pair) * mat.row_u32_stride;

  F32x4 sum[R] = {};

  auto load_group =
      [&](uint g, uint slices, thread uint4(&words)[R], thread uchar(&zp_raw)[R][2], thread bfloat4(&sc_raw)[R]) {
        UZU_UNROLL(full)
        for (uint r = 0; r < R; ++r) {
          uint base_row = row0 + r * 16;
          const device uint* tile = mat.w + size_t(g) * 8 * mat.out_dim + base_row * (slices * 4);
          if (slices == 2)
            words[r] = load_cache_control<CachePolicy::BypassL1L2>(reinterpret_cast<const device uint4*>(tile) + lane);
          else
            words[r] = uint4(
                load_cache_control<CachePolicy::BypassL1L2>(reinterpret_cast<const device uint2*>(tile) + lane),
                0u,
                0u
            );
          if (mat.expert_format != MoeExpertFormat::Nvfp4) {
            UZU_UNROLL(full)
            for (uint h = 0; h < 2; ++h)
              zp_raw[r][h] = mat.zp[g * (mat.out_dim / 2) + (base_row + cell.x + h * 8) / 2];
            sc_raw[r] =
                *reinterpret_cast<const device bfloat4*>(mat.affine_scales() + g * mat.out_dim + base_row + cell.y * 4);
          }
        }
      };

  auto consume_group = [&](uint g,
                           uint slices,
                           const thread uint4(&words)[R],
                           const thread uchar(&zp_raw)[R][2],
                           const thread bfloat4(&sc_raw)[R]) {
    BF16x8 a0[2];
    UZU_UNROLL(full)
    for (uint k = 0; k < slices; ++k)
      a0[k] = as_type<BF16x8>(input[input_base + g * 8 + k * 4 + cell.y]);
    UZU_UNROLL(full)
    for (uint r = 0; r < R; ++r) {
      uint base_row = row0 + r * 16;
      half origin[2];
      float4 scale;
      if (mat.expert_format == MoeExpertFormat::Nvfp4) {
        origin[0] = 0;
        origin[1] = 0;
        scale = float4(mat.global_scale);
      } else {
        UZU_UNROLL(full)
        for (uint h = 0; h < 2; ++h) {
          uint row = base_row + cell.x + h * 8;
          origin[h] = as_type<half>(ushort(0x6400u | ((uint(zp_raw[r][h]) >> ((row % 2) * 4)) & 15u)));
        }
        scale = float4(sc_raw[r]);
      }
      F16x8 b0[2], b1[2];
      UZU_UNROLL(full)
      for (uint k = 0; k < slices; ++k) {
        uint pkt = g * 8 + k * 4 + cell.y;
        b0[k] = mat.unpack<true>(words[r][k * 2], origin[0], base_row + cell.x, pkt);
        b1[k] = mat.unpack<true>(words[r][k * 2 + 1], origin[1], base_row + cell.x + 8, pkt);
      }
      F32x4 product = {};
      UZU_UNROLL(full)
      for (uint k = 0; k < slices; ++k) {
        product = fgemm8x16x16(a0[k].lo, F16x8(b0[k].lo, b1[k].lo), product);
        product = fgemm8x16x16(a0[k].hi, F16x8(b0[k].hi, b1[k].hi), product);
      }
      sum[r] = fma(scale, product, sum[r]);
    }
  };

  auto accumulate_group = [&](uint g, uint slices) {
    uint4 words[R];
    uchar zp_raw[R][2];
    bfloat4 sc_raw[R];
    load_group(g, slices, words, zp_raw, sc_raw);
    consume_group(g, slices, words, zp_raw, sc_raw);
  };

  uint full_groups = mat.in_dim / 64;
  if (ctx.sh.batch <= 4) {
    // Hoist 4 uint4 weight tiles (b=1) or 2 (b=2..4) + raw zp/scales back-to-back to saturate DRAM MLP.
    auto run_hoisted = [&](auto batch_tag) {
      constexpr uint B = decltype(batch_tag)::value;
      uint g = 0;
      for (; g + B <= full_groups; g += B) {
        uint4 words[B][R];
        uchar zp_raw[B][R][2];
        bfloat4 sc_raw[B][R];
        UZU_UNROLL(full)
        for (uint u = 0; u < B; ++u)
          load_group(g + u, 2, words[u], zp_raw[u], sc_raw[u]);
        UZU_UNROLL(full)
        for (uint u = 0; u < B; ++u)
          consume_group(g + u, 2, words[u], zp_raw[u], sc_raw[u]);
      }
      for (; g < full_groups; ++g)
        accumulate_group(g, 2);
    };
    if (ctx.sh.batch == 1)
      run_hoisted(integral_constant<uint, R == 1 ? 4u : 2u>{});
    else
      run_hoisted(integral_constant<uint, 2u>{});
  } else {
    UZU_UNROLL(2)
    for (uint g = 0; g < full_groups; ++g)
      accumulate_group(g, 2);
  }
  if (mat.in_dim % 64)
    accumulate_group(full_groups, 1);

  if (cell.x < w.chunk_m) {
    UZU_UNROLL(full)
    for (uint r = 0; r < R; ++r)
      store(cell.x, r * 16 + cell.y * 4, sum[r]);
  }
}

// Scalar SIMD dot product directly over MoePrepareExperts 16-row tiles (4 K-lanes per output row).
template <uint M, typename XPtr, typename InputRow, typename Emit>
METAL_FUNC void project_tiled_simd(
    ExpertSlice mat,
    XPtr input,
    const thread uint2 (&pairs)[M],
    uint row0,
    uint lane,
    InputRow input_row,
    Emit emit
) {
  ushort2 cell = lane_cell(lane);
  uint weight_rows[2] = {row0 + cell.x, row0 + cell.x + 8};
  uint input_bases[M];
  UZU_UNROLL(full)
  for (uint t = 0; t < M; ++t)
    input_bases[t] = input_row(pairs[t]) * mat.row_u32_stride;

  float2 acc[M] = {};

  auto accumulate_group = [&](uint g, uint slices) {
    const device uint* tile = mat.w + size_t(g) * 8 * mat.out_dim + row0 * (slices * 4);
    uint4 words;
    if (slices == 2)
      words = load_cache_control<CachePolicy::BypassL1L2>(reinterpret_cast<const device uint4*>(tile) + lane);
    else
      words = uint4(
          load_cache_control<CachePolicy::BypassL1L2>(reinterpret_cast<const device uint2*>(tile) + lane),
          0u,
          0u
      );
    half origin[2];
    float2 scale;
    UZU_UNROLL(full)
    for (uint h = 0; h < 2; ++h) {
      uint row = weight_rows[h];
      origin[h] = mat.origin(g, row);
      scale[h] = mat.scale(g, row);
    }
    float2 prod[M] = {};
    UZU_UNROLL(full)
    for (uint k = 0; k < slices; ++k) {
      F16x8 b0 = mat.unpack<true>(words[k * 2], origin[0], weight_rows[0], g * 8 + k * 4 + cell.y);
      F16x8 b1 = mat.unpack<true>(words[k * 2 + 1], origin[1], weight_rows[1], g * 8 + k * 4 + cell.y);
      uint pkt = g * 8 + k * 4 + cell.y;
      UZU_UNROLL(full)
      for (uint t = 0; t < M; ++t) {
        BF16x8 a = as_type<BF16x8>(input[input_bases[t] + pkt]);
        float4 alo = float4(a.lo), ahi = float4(a.hi);
        prod[t][0] += dot(alo, float4(b0.lo)) + dot(ahi, float4(b0.hi));
        prod[t][1] += dot(alo, float4(b1.lo)) + dot(ahi, float4(b1.hi));
      }
    }
    UZU_UNROLL(full)
    for (uint t = 0; t < M; ++t)
      acc[t] = fma(scale, prod[t], acc[t]);
  };
  UZU_UNROLL(2)
  for (uint g = 0; g < mat.in_dim / 64; ++g)
    accumulate_group(g, 2);
  if (mat.in_dim % 64)
    accumulate_group(mat.in_dim / 64, 1);

  UZU_UNROLL(full)
  for (uint t = 0; t < M; ++t) {
    float2 v = acc[t];
    v += simd_shuffle_xor(v, 1u);
    v += simd_shuffle_xor(v, 8u);
    if (cell.y == 0) {
      emit(t, row0 + cell.x, v[0]);
      emit(t, row0 + cell.x + 8, v[1]);
    }
  }
}

template <MoeMatmul MATMUL, typename Projection>
METAL_FUNC void project_expert_block(WorkChunk w, Projection projection) {
  // One row uses the dot product. Multiple rows share a weight tile on the matrix unit.
  if (projection.ctx.sh.batch == 1u && !is_mxu(MATMUL)) {
    projection.dot({w.token_slot(projection.ctx.grouped_pairs, 0)});
    return;
  }
  if constexpr (MATMUL == MoeMatmul::Mxu16x16x16) {
    if (projection.ctx.sh.expert_format != MoeExpertFormat::MiraiS && projection.ctx.sh.batch <= 4 && w.chunk_m == 1) {
      projection.dot({w.token_slot(projection.ctx.grouped_pairs, 0)});
      return;
    }
  }
  if constexpr (MATMUL == MoeMatmul::Mxu8x16x16) {
    if (w.chunk_m <= 8) {
      projection.matrix_narrow(w);
      return;
    }
  }
  if constexpr (is_mxu(MATMUL)) {
    if (projection.ctx.sh.batch > 16 && w.chunk_m > 16)
      projection.template matrix<2>(w);
    else
      projection.template matrix<1>(w);
    return;
  }
  if constexpr (MATMUL == MoeMatmul::SimdMat8x8x8) {
    if (w.chunk_m > 4) {
      projection.matrix_simd8(w);
      return;
    }
  }
  for (uint i = 0; i < w.chunk_m; i += 2) {
    uint2 a = w.token_slot(projection.ctx.grouped_pairs, i);
    if (i + 1 < w.chunk_m) {
      uint2 b = w.token_slot(projection.ctx.grouped_pairs, i + 1);
      projection.dot({a, b});
    } else {
      projection.dot({a});
    }
    if ((Projection::uses_shared_output || projection.ctx.sh.expert_format == MoeExpertFormat::MiraiS) &&
        i + 2 < w.chunk_m)
      threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

template <bool INT8>
METAL_FUNC void rotate_mirai_s_input(MoeCtx ctx, uint workers, uint simdgroups, uint worker, uint sg, uint lane) {
  const uint groups_per_row = ctx.sh.model_dim / 128u;
  const uint total = ctx.sh.batch * groups_per_row;
  const device bfloat* src = reinterpret_cast<const device bfloat*>(ctx.input_pkts);
  for (uint idx = worker * simdgroups + sg; idx < total; idx += workers * simdgroups) {
    const uint token = idx / groups_per_row;
    const uint col = (idx % groups_per_row) * 128u + lane * 4u;
    const size_t base = size_t(token) * ctx.sh.model_dim + col;
    float4 v =
        hadamard::apply_signs(float4(*reinterpret_cast<const device bfloat4*>(src + base)), ctx.w->up_input_signs, col);
    v = hadamard::simdgroup_transform_vector(ushort(lane), v, 128u);
    if constexpr (INT8) {
      const auto qg = quantize_simd_group<4u>(v);
      *reinterpret_cast<coherent(device) device vec<int8_t, 4>*>(
          reinterpret_cast<coherent(device) device int8_t*>(ctx.rotated_input) + base
      ) = qg.q;
      if (lane == 0u)
        ctx.input_scales[idx] = qg.scale;
    } else {
      *reinterpret_cast<coherent(device) device bfloat4*>(
          reinterpret_cast<coherent(device) device bfloat*>(ctx.rotated_input) + base
      ) = bfloat4(v);
    }
  }
}

// Finalizes a 128-col H128 block once all 4 32-col GateUp strips for (chunk, h_block/128) have written up_gate_tmp.
// Returns true on the winning threadgroup (the 4th strip), which has populated hidden_output for this 128-col block.
template <bool INT8>
METAL_FUNC bool finish_mirai_s_gate_up(MoeCtx ctx, WorkChunk w, uint expert, uint h_block, uint sg, uint lane) {
  const MoeShape sh = ctx.sh;
  uint2 p0 = w.token_slot(ctx.grouped_pairs, 0u);
  uint chunk_id = p0.x * sh.num_active() + p0.y;
  uint h128_idx = h_block / 128u;
  uint h128_blocks = sh.hidden_dim / 128u;
  device atomic_uint* h128_base_arr =
      sh.batch == 1u
          ? (ctx.arrivals + (4u + sh.num_active()) * 16u + sh.model_dim / 32u)
          : (ctx.arrivals + sh.batch * 16u + sizeof(BatchSync) / sizeof(atomic_uint) + sh.batch * sh.num_active());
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
  auto hidden_i8 = reinterpret_cast<coherent(device) device int8_t*>(ctx.hidden_output);
  for (uint t = sg; t < w.chunk_m; t += 4u) {
    uint2 pair = w.token_slot(ctx.grouped_pairs, t);
    size_t row = size_t(pair.x) * sh.num_active() + pair.y;
    auto src = ctx.up_gate_tmp + row * (2u * sh.hidden_dim) + col;
    float4 u = float4(*reinterpret_cast<const coherent(device) device bfloat4*>(src));
    float4 g = float4(*reinterpret_cast<const coherent(device) device bfloat4*>(src + sh.hidden_dim));
    float4 h = activate_hidden_mirai_s_f32(u, g, sh.activation, *ctx.w, expert, sh.hidden_dim, col, lane);
    if constexpr (INT8) {
      const auto qg = quantize_simd_group<4u>(h);
      *reinterpret_cast<coherent(device) device vec<int8_t, 4>*>(hidden_i8 + row * sh.hidden_dim + col) = qg.q;
      if (lane == 0u)
        ctx.hidden_scales[row * h128_blocks + h128_idx] = qg.scale;
    } else {
      *reinterpret_cast<coherent(device) device bfloat4*>(ctx.hidden_output + row * sh.hidden_dim + col) = bfloat4(h);
    }
  }
  return true;
}

struct GateUpBlock {
  MoeCtx ctx;
  uint expert, h_block, sg, lane;
  static constant constexpr bool uses_shared_output = true;

  METAL_FUNC uint first_row() const { return (sg / 2) * ctx.sh.hidden_dim + h_block + (sg % 2) * 16; }

  METAL_FUNC coherent(device) device bfloat* up_gate_dst(uint2 pair, uint row_offset) const {
    return ctx.up_gate_tmp + (size_t(pair.x) * ctx.sh.num_active() + pair.y) * (2u * ctx.sh.hidden_dim) + row_offset;
  }

  METAL_FUNC void activate(uint i, uint2 pair) const {
    size_t row = size_t(pair.x) * ctx.sh.num_active() + pair.y;
    auto up = ctx.tgm + i * 64 + lane;
    ctx.hidden_output[row * ctx.sh.hidden_dim + h_block + lane] = activate_hidden(
        up[0],
        up[32],
        ctx.sh.activation,
        ctx.sh.expert_format,
        *ctx.w,
        ctx.sh.hidden_dim,
        h_block + lane,
        lane
    );
  }

  template <uint M>
  METAL_FUNC void dot(const thread uint2 (&pairs)[M]) const {
    uint row_start = first_row();
    if (ctx.sh.expert_format == MoeExpertFormat::MiraiS) {
      TailBitingSlice mat = ctx.up_tail_biting(expert);
      project_mirai_s_dot<M, 1u>(
          mat,
          ctx.expert_input_pkts(),
          pairs,
          row_start,
          false,
          lane,
          [](uint2 p) { return p.x; },
          [&](uint t, uint col, float v) { *up_gate_dst(pairs[t], row_start + col) = bfloat(v); }
      );
      return;
    }
    threadgroup float* tgm_dst = ctx.tgm + sg * 16;
    ExpertSlice mat = ctx.up_expert(expert);
    auto emit = [&](uint t, uint row, float v) { tgm_dst[t * 64 + row - row_start] = v; };
    if (ctx.sh.tiled_weights) {
      project_tiled_simd<M>(mat, ctx.input_pkts, pairs, row_start, lane, [](uint2 p) { return p.x; }, emit);
    } else {
      auto x_base = [&](uint t) { return pairs[t].x * (ctx.sh.model_dim / 8u); };
      project_dot_rows<M, 4>(mat, ctx.input_pkts, x_base, row_start, 16, lane, emit);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg < M)
      activate(sg, pairs[sg]);
  }

  template <uint PANELS>
  METAL_FUNC void matrix(WorkChunk w) const {
    uint row_start = first_row();
    if (ctx.sh.expert_format == MoeExpertFormat::MiraiS) {
      project_mirai_s_nax_int8<PANELS, false, 1u>(
          ctx.grouped_pairs,
          w,
          ctx.up_tail_biting(expert),
          ctx.expert_input_pkts(),
          ctx.input_scales,
          row_start,
          false,
          lane,
          [](uint2 pair) { return pair.x; },
          [&](uint i, uint col, float4 vals) {
            *reinterpret_cast<coherent(device) device bfloat4*>(
                up_gate_dst(w.token_slot(ctx.grouped_pairs, i), row_start + col)
            ) = bfloat4(vals);
          }
      );
      return;
    }
    project_nax<PANELS>(
        ctx.grouped_pairs,
        w,
        ctx.up_expert(expert),
        ctx.input_pkts,
        row_start,
        lane,
        [](uint2 pair) { return pair.x; },
        [&](uint i, uint col, float4 vals) {
          auto dst = ctx.tgm + i * 64 + sg * 16 + col;
          *reinterpret_cast<threadgroup float4*>(dst) = vals;
        }
    );
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint tok_rel = sg; tok_rel < w.chunk_m; tok_rel += 4) {
      uint2 pair = w.token_slot(ctx.grouped_pairs, tok_rel);
      activate(tok_rel, pair);
    }
  }

  METAL_FUNC void matrix_narrow(WorkChunk w) const {
    uint row_start = first_row();
    if (ctx.sh.expert_format == MoeExpertFormat::MiraiS) {
      project_mirai_s_nax_int8<1, true, 1u>(
          ctx.grouped_pairs,
          w,
          ctx.up_tail_biting(expert),
          ctx.expert_input_pkts(),
          ctx.input_scales,
          row_start,
          false,
          lane,
          [](uint2 pair) { return pair.x; },
          [&](uint i, uint col, float4 vals) {
            *reinterpret_cast<coherent(device) device bfloat4*>(
                up_gate_dst(w.token_slot(ctx.grouped_pairs, i), row_start + col)
            ) = bfloat4(vals);
          }
      );
      return;
    }
    project_nax_narrow(
        ctx,
        w,
        ctx.up_expert(expert),
        ctx.input_pkts,
        row_start,
        lane,
        [](uint2 pair) { return pair.x; },
        [&](uint i, uint col, float4 vals) {
          auto dst = ctx.tgm + i * 64 + sg * 16 + col;
          *reinterpret_cast<threadgroup float4*>(dst) = vals;
        }
    );
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint tok_rel = sg; tok_rel < w.chunk_m; tok_rel += 4) {
      uint2 pair = w.token_slot(ctx.grouped_pairs, tok_rel);
      activate(tok_rel, pair);
    }
  }

  METAL_FUNC void matrix_simd8(WorkChunk w) const {
    uint row_start = first_row();
    for (uint tok0 = 0; tok0 < w.chunk_m; tok0 += 16) {
      uint tok_count = min(16u, w.chunk_m - tok0);
      if (ctx.sh.expert_format == MoeExpertFormat::MiraiS) {
        project_mirai_s_simd<1u>(
            ctx.grouped_pairs,
            w,
            ctx.up_tail_biting(expert),
            ctx.expert_input_pkts(),
            row_start,
            tok0,
            tok_count,
            lane,
            [](uint2 pair) { return pair.x; },
            [&](uint t_rel, uint col, float v) {
              *up_gate_dst(w.token_slot(ctx.grouped_pairs, tok0 + t_rel), row_start + col) = bfloat(v);
            }
        );
        continue;
      }
      project_simd8(
          ctx.grouped_pairs,
          w,
          ctx.up_expert(expert),
          ctx.input_pkts,
          row_start,
          tok0,
          tok_count,
          lane,
          [](uint2 pair) { return pair.x; },
          [&](uint t_rel, uint col, float2 vals) {
            auto dst = ctx.tgm + t_rel * 64 + sg * 16 + col;
            *reinterpret_cast<threadgroup float2*>(dst) = vals;
          }
      );
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint t_rel = sg; t_rel < tok_count; t_rel += 4) {
        uint2 pair = w.token_slot(ctx.grouped_pairs, tok0 + t_rel);
        activate(t_rel, pair);
      }
      if (tok0 + 16 < w.chunk_m)
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
};

// Between the last router row and the published routes the memory bus would idle. Threadgroups without work until
// then read what is needed next, so that the system cache serves it: the expert biases for the SIMD group that
// ranks the routes, and one burst of the shared experts' weights per SIMD group once half of the router is in.
template <bool TILED_READ_AHEAD>
METAL_FUNC void read_ahead(
    MoeCtx ctx,
    device atomic_uint* router_arrivals,
    uint router_producers,
    uint reader,
    uint readers,
    uint simdgroups,
    uint sg,
    uint lane,
    bool read_shared_up = true
) {
  const MoeShape sh = ctx.sh;
  const bool biased = sh.routing_mode != MoeRoutingMode::Softmax && sh.routing_mode != MoeRoutingMode::Sigmoid;
  // Only the 4-bit tiled/MXU path has a fixed 512-byte-block shared weight layout for read-ahead.
  const bool shared = TILED_READ_AHEAD && sh.num_shared > 0 && sh.expert_format != MoeExpertFormat::MiraiS;
  if (!biased && !shared)
    return;

  uint kept = 0;
  if (biased && reader == 0) {
    for (uint e = sg * 32 + lane; e < sh.num_routed; e += simdgroups * 32)
      kept ^= as_type<uint>(ctx.w->expert_bias[e]);
  }
  if (shared) {
    if (sg == 0 && lane == 0) {
      wait_for_count_relaxed(router_arrivals, router_producers / 2);
    }
    threadgroup_barrier(mem_flags::mem_none);
    constexpr uint BURST = 8;
    uint up_blocks = read_shared_up ? sh.num_shared * (2 * sh.hidden_dim) * (sh.model_dim / 2) / 512 : 0u;
    uint down_blocks = sh.num_shared * sh.model_dim * (sh.hidden_dim / 2) / 512;
    auto up = reinterpret_cast<const device uint4*>(ctx.w->shared_up_weights);
    auto down = reinterpret_cast<const device uint4*>(ctx.w->shared_down_weights);
    uint4 block = uint4(0);
    UZU_UNROLL(full)
    for (uint n = 0; n < BURST; ++n) {
      uint i = (reader + n * readers) * simdgroups + sg;
      if (i < up_blocks)
        block ^= load_cache_control<CachePolicy::BypassL1L2>(up + i * 32 + lane);
      else if (i < up_blocks + down_blocks)
        block ^= load_cache_control<CachePolicy::BypassL1L2>(down + (i - up_blocks) * 32 + lane);
    }
    kept ^= block.x ^ block.y ^ block.z ^ block.w;
  }
  // A load whose value is never stored is not issued.
  ctx.tgm[sg * 32 + lane] = as_type<float>(kept);
}

METAL_FUNC void route_small_batch(
    MoeCtx ctx,
    device atomic_uint* ready,
    uint workers,
    uint worker,
    uint sg,
    uint lane
) {
  MoeShape sh = ctx.sh;
  uint rows = sh.num_routed;
  uint routed_groups = div_ceil(rows, 4u);
  uint row_groups = min(workers, routed_groups + (sh.has_shared_gate ? 1u : 0u));
  if (worker >= row_groups)
    return;
  uint first = worker * 4u + sg;
  for (uint expert = first; expert < rows; expert += workers * 4u) {
    float sum[4];
    float bias = sh.has_bias && lane == 0 ? float(ctx.w->router_bias[expert]) : 0.0f;
    UZU_UNROLL(full)
    for (uint t = 0; t < sh.batch; ++t)
      sum[t] = bias;
    auto step_k = [&](uint k) {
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
    };
    // Use shorter router load bursts when at least half the grid can prefetch shared expert weights.
    bool prefetch_shared = sh.tiled_weights && sh.num_shared > 0 && workers - row_groups >= row_groups;
    if (sh.batch == 1 && !prefetch_shared) {
      uint k = 0;
      for (; k + 2048 <= sh.model_dim; k += 2048) {
        uint4 w[8];
        UZU_UNROLL(full)
        for (uint u = 0; u < 8; ++u)
          w[u] = load_cache_control<CachePolicy::BypassL1L2>(
              ctx.router_weight_pkts() + ((k + u * 256) / 8) * rows + expert * 32 + lane
          );
        UZU_UNROLL(full)
        for (uint u = 0; u < 8; ++u)
          sum[0] += dot_packet(ctx.input_pkts[(k + u * 256) / 8 + lane], w[u]);
      }
      UZU_UNROLL(8)
      for (; k < sh.model_dim; k += 256)
        step_k(k);
    } else {
      UZU_UNROLL(4)
      for (uint k = 0; k < sh.model_dim; k += 256)
        step_k(k);
    }
    UZU_UNROLL(full)
    for (uint t = 0; t < sh.batch; ++t) {
      float value = simd_sum(sum[t]);
      if (lane == 0)
        write_router_logit(ctx, expert, t, value, false);
    }
  }
  if (sh.has_shared_gate && worker == (routed_groups % workers) && sg < sh.batch) {
    float shared_score = sigmoid(shared_gate_logit(ctx, sg, lane));
    auto ids = ctx.expert_ids + sg * sh.num_active();
    auto scores = ctx.expert_scores + sg * sh.num_active();
    SPECIALIZED_STRIDED_FOR(uint, s, lane, 32u, sh.num_shared) {
      ids[s] = s;
      scores[s] = shared_score;
    }
  }

  threadgroup_barrier(mem_flags::mem_device);
  if (sg < sh.batch && last_producer(ctx.arrivals + sg * 16, row_groups, lane)) {
    route_token(ctx, sg, lane);
    simdgroup_barrier(mem_flags::mem_device);
    if (lane == 0)
      grid_publish(ready);
  }
}

METAL_FUNC void finish_down_output_block(MoeCtx ctx, float v, size_t idx, uint col, uint lane) {
  ctx.output[idx] = down_output(v, ctx.sh.expert_format, ctx.w->down_output_signs, col, lane);
}

struct DownBlock {
  MoeCtx ctx;
  uint expert, row_start, row_count, sg, lane;
  static constant constexpr bool uses_shared_output = false;

  METAL_FUNC void emit_mirai_s_down(uint2 pair, uint t_rel) const {
    const device uint* down_out_signs = ctx.w->down_output_signs + size_t(expert) * (ctx.sh.model_dim / 32u);
    uint col = row_start + lane * 4u;
    float4 v = *reinterpret_cast<threadgroup float4*>(ctx.tgm + t_rel * 128u + lane * 4u);
    v = hadamard::simdgroup_transform_vector(ushort(lane), v, 128u);
    v = hadamard::apply_signs(v, down_out_signs, col);
    v *= ctx.expert_scores[size_t(pair.x) * ctx.sh.num_active() + pair.y];
    auto dst = ctx.down_accum + size_t(pair.x) * ctx.sh.model_dim + col;
    UZU_UNROLL(full)
    for (uint j = 0; j < 4u; ++j)
      atomic_fetch_add_explicit(dst + j, v[j], memory_order_relaxed);
  }

  METAL_FUNC void finish_mirai_s_down(WorkChunk w, uint tok0, uint tok_count) const {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint t = sg; t < tok_count; t += 4u)
      emit_mirai_s_down(w.token_slot(ctx.grouped_pairs, tok0 + t), t);
  }

  template <uint M>
  METAL_FUNC void dot(const thread uint2 (&pairs)[M]) const {
    if (row_start >= ctx.sh.model_dim)
      return;
    if (ctx.sh.expert_format == MoeExpertFormat::MiraiS) {
      auto hidden_row = [&](uint2 pair) { return pair.x * ctx.sh.num_active() + pair.y; };
      project_mirai_s_dot<M>(
          ctx.down_tail_biting(expert),
          ctx.hidden_pkts(),
          pairs,
          row_start + sg * 32u,
          false,
          lane,
          hidden_row,
          [&](uint t, uint col, float v) { ctx.tgm[t * 128u + sg * 32u + col] = v; }
      );
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sg < M)
        emit_mirai_s_down(pairs[sg], sg);
      return;
    }
    ExpertSlice mat = ctx.down_expert(expert);
    float scores[M];
    UZU_UNROLL(full)
    for (uint t = 0; t < M; ++t)
      scores[t] = ctx.expert_scores[size_t(pairs[t].x) * ctx.sh.num_active() + pairs[t].y];
    auto emit = [&](uint t, uint row, float v) {
      auto out = ctx.down_accum + size_t(pairs[t].x) * mat.out_dim + row;
      atomic_fetch_add_explicit(out, v * scores[t], memory_order_relaxed);
    };
    if (ctx.sh.tiled_weights) {
      auto hidden_row = [&](uint2 pair) { return pair.x * ctx.sh.num_active() + pair.y; };
      project_tiled_simd<M>(mat, ctx.hidden_pkts(), pairs, row_start, lane, hidden_row, emit);
    } else {
      uint input_stride = ctx.sh.hidden_dim / 8u;
      auto x_base = [&](uint t) { return (pairs[t].x * ctx.sh.num_active() + pairs[t].y) * input_stride; };
      project_dot_rows<M, 4>(mat, ctx.hidden_pkts(), x_base, row_start, row_count, lane, emit);
    }
  }

  template <uint PANELS>
  METAL_FUNC void matrix(WorkChunk w) const {
    if (row_start >= ctx.sh.model_dim)
      return;
    auto hidden_row = [&](uint2 pair) { return pair.x * ctx.sh.num_active() + pair.y; };
    if (ctx.sh.expert_format == MoeExpertFormat::MiraiS) {
      project_mirai_s_nax_int8<PANELS, false>(
          ctx.grouped_pairs,
          w,
          ctx.down_tail_biting(expert),
          ctx.hidden_pkts(),
          ctx.hidden_scales,
          row_start + sg * 32u,
          false,
          lane,
          hidden_row,
          [&](uint i, uint col, float4 vals) {
            *reinterpret_cast<threadgroup float4*>(ctx.tgm + i * 128u + sg * 32u + col) = vals;
          }
      );
      finish_mirai_s_down(w, 0u, w.chunk_m);
      return;
    }
    project_nax<PANELS>(
        ctx.grouped_pairs,
        w,
        ctx.down_expert(expert),
        ctx.hidden_pkts(),
        row_start,
        lane,
        hidden_row,
        [&](uint i, uint col, float4 vals) {
          uint2 pair = w.token_slot(ctx.grouped_pairs, i);
          vals *= ctx.expert_scores[hidden_row(pair)];
          auto dst = ctx.down_accum + size_t(pair.x) * ctx.sh.model_dim + row_start + col;
          UZU_UNROLL(full)
          for (uint j = 0; j < 4; ++j) {
            atomic_fetch_add_explicit(dst + j, vals[j], memory_order_relaxed);
          }
        }
    );
  }

  METAL_FUNC void matrix_narrow(WorkChunk w) const {
    if (row_start >= ctx.sh.model_dim)
      return;
    auto hidden_row = [&](uint2 pair) { return pair.x * ctx.sh.num_active() + pair.y; };
    if (ctx.sh.expert_format == MoeExpertFormat::MiraiS) {
      project_mirai_s_nax_int8<1, true>(
          ctx.grouped_pairs,
          w,
          ctx.down_tail_biting(expert),
          ctx.hidden_pkts(),
          ctx.hidden_scales,
          row_start + sg * 32u,
          false,
          lane,
          hidden_row,
          [&](uint i, uint col, float4 vals) {
            *reinterpret_cast<threadgroup float4*>(ctx.tgm + i * 128u + sg * 32u + col) = vals;
          }
      );
      finish_mirai_s_down(w, 0u, w.chunk_m);
      return;
    }
    project_nax_narrow(
        ctx,
        w,
        ctx.down_expert(expert),
        ctx.hidden_pkts(),
        row_start,
        lane,
        hidden_row,
        [&](uint i, uint col, float4 vals) {
          uint2 pair = w.token_slot(ctx.grouped_pairs, i);
          vals *= ctx.expert_scores[hidden_row(pair)];
          auto dst = ctx.down_accum + size_t(pair.x) * ctx.sh.model_dim + row_start + col;
          UZU_UNROLL(full)
          for (uint j = 0; j < 4; ++j) {
            atomic_fetch_add_explicit(dst + j, vals[j], memory_order_relaxed);
          }
        }
    );
  }

  METAL_FUNC void matrix_simd8(WorkChunk w) const {
    if (row_start >= ctx.sh.model_dim)
      return;
    auto hidden_row = [&](uint2 pair) { return pair.x * ctx.sh.num_active() + pair.y; };
    for (uint tok0 = 0; tok0 < w.chunk_m; tok0 += 16) {
      uint tok_count = min(16u, w.chunk_m - tok0);
      if (ctx.sh.expert_format == MoeExpertFormat::MiraiS) {
        project_mirai_s_simd(
            ctx.grouped_pairs,
            w,
            ctx.down_tail_biting(expert),
            ctx.hidden_pkts(),
            row_start + sg * 32u,
            tok0,
            tok_count,
            lane,
            hidden_row,
            [&](uint t_rel, uint col, float v) { ctx.tgm[t_rel * 128u + sg * 32u + col] = v; }
        );
        finish_mirai_s_down(w, tok0, tok_count);
        if (tok0 + 16 < w.chunk_m)
          threadgroup_barrier(mem_flags::mem_threadgroup);
        continue;
      }
      project_simd8(
          ctx.grouped_pairs,
          w,
          ctx.down_expert(expert),
          ctx.hidden_pkts(),
          row_start,
          tok0,
          tok_count,
          lane,
          hidden_row,
          [&](uint t_rel, uint col, float2 vals) {
            uint2 pair = w.token_slot(ctx.grouped_pairs, tok0 + t_rel);
            vals *= ctx.expert_scores[hidden_row(pair)];
            auto dst = ctx.down_accum + size_t(pair.x) * ctx.sh.model_dim + row_start + col;
            atomic_fetch_add_explicit(dst, vals[0], memory_order_relaxed);
            atomic_fetch_add_explicit(dst + 1, vals[1], memory_order_relaxed);
          }
      );
    }
  }
};

template <MoeMatmul MATMUL>
METAL_FUNC void down_resident_block(MoeCtx ctx, uint expert, uint slot, uint block, uint sg, uint lane) {
  float score = ctx.expert_scores[slot];
  if (ctx.sh.expert_format == MoeExpertFormat::MiraiS) {
    uint base = block * 128u;
    TailBitingSlice mat = ctx.down_tail_biting(expert);
    auto out = ctx.tgm + sg * 32u;
    WorkChunk single{slot, block, slot, 1, false};
    if constexpr (MATMUL == MoeMatmul::Mxu8x16x16) {
      project_mirai_s_nax_int8<1, true>(
          ctx.grouped_pairs,
          single,
          mat,
          ctx.hidden_pkts(),
          ctx.hidden_scales,
          base + sg * 32u,
          false,
          lane,
          [&](uint2 pair) { return pair.y; },
          [&](uint, uint col, float4 v) { *reinterpret_cast<threadgroup float4*>(out + col) = v; }
      );
    } else if constexpr (MATMUL == MoeMatmul::Mxu16x16x16) {
      project_mirai_s_nax_int8<1, false>(
          ctx.grouped_pairs,
          single,
          mat,
          ctx.hidden_pkts(),
          ctx.hidden_scales,
          base + sg * 32u,
          false,
          lane,
          [&](uint2 pair) { return pair.y; },
          [&](uint, uint col, float4 v) { *reinterpret_cast<threadgroup float4*>(out + col) = v; }
      );
    } else {
      uint2 pairs[1] = {uint2(0, slot)};
      project_mirai_s_dot<1u>(
          mat,
          ctx.hidden_pkts(),
          pairs,
          base + sg * 32u,
          false,
          lane,
          [](uint2 p) { return p.y; },
          [&](uint, uint col, float v) { out[col] = v; }
      );
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
      uint col = base + lane * 4u;
      float4 v = *reinterpret_cast<threadgroup float4*>(ctx.tgm + lane * 4u);
      v = hadamard::simdgroup_transform_vector(ushort(lane), v, 128u);
      v = hadamard::apply_signs(v, ctx.w->down_output_signs + size_t(expert) * (ctx.sh.model_dim / 32u), col);
      v *= score;
      auto dst = ctx.down_accum + size_t(slot) * ctx.sh.model_dim + col;
      UZU_UNROLL(full)
      for (uint j = 0; j < 4u; ++j)
        atomic_store_explicit(dst + j, v[j], memory_order_relaxed);
      simdgroup_barrier(mem_flags::mem_device);
      if (last_producer(ctx.arrivals + (4 + ctx.sh.num_active()) * 16 + block, ctx.sh.num_active(), lane)) {
        float4 sum = 0.0f;
        UZU_UNROLL(16)
        for (uint s = 0; s < ctx.sh.num_active(); ++s) {
          auto src = ctx.down_accum + size_t(s) * ctx.sh.model_dim + col;
          UZU_UNROLL(full)
          for (uint j = 0; j < 4u; ++j)
            sum[j] += atomic_load_explicit(src + j, memory_order_relaxed);
        }
        *reinterpret_cast<device bfloat4*>(ctx.output + col) = bfloat4(sum);
      }
    }
    return;
  }

  ExpertSlice mat = ctx.down_expert(expert);
  uint base = block * 32;
  auto out = ctx.tgm + sg * 32;
  if constexpr (MATMUL == MoeMatmul::Mxu8x16x16) {
    WorkChunk single{slot, block, slot, 1, false};
    project_nax_narrow<2>(
        ctx,
        single,
        mat,
        ctx.hidden_pkts(),
        base,
        lane,
        [&](uint2 pair) { return pair.y; },
        [&](uint, uint col, float4 v) { *reinterpret_cast<threadgroup float4*>(out + col) = v * score; }
    );
  } else if constexpr (MATMUL == MoeMatmul::Mxu16x16x16) {
    WorkChunk single{slot, block, slot, 1, false};
    for (uint r = 0; r < 32; r += 16)
      project_nax<1>(
          ctx.grouped_pairs,
          single,
          mat,
          ctx.hidden_pkts(),
          base + r,
          lane,
          [&](uint2 pair) { return pair.y; },
          [&](uint, uint col, float4 v) { *reinterpret_cast<threadgroup float4*>(out + r + col) = v * score; }
      );
  } else if (ctx.sh.tiled_weights) {
    uint2 pairs[1] = {uint2(0, slot)};
    auto emit = [&](uint, uint row, float value) { out[row - base] = value * score; };
    for (uint r = 0; r < 32; r += 16)
      project_tiled_simd<1>(mat, ctx.hidden_pkts(), pairs, base + r, lane, [](uint2 p) { return p.y; }, emit);
  } else {
    auto x_base = [&](uint) { return slot * mat.row_u32_stride; };
    auto emit = [&](uint, uint row, float value) { out[row - base] = value * score; };
    project_dot_rows<1, 4>(mat, ctx.hidden_pkts(), x_base, base, 32, lane, emit);
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);
  // Every slot stores a row of its own and the last to arrive adds them in slot order: nothing has to start
  // zeroed and the sum does not depend on the order of arrival.
  atomic_store_explicit(ctx.down_accum + slot * mat.out_dim + base + lane, out[lane], memory_order_relaxed);
  simdgroup_barrier(mem_flags::mem_device);
  if (last_producer(ctx.arrivals + (4 + ctx.sh.num_active()) * 16 + block, ctx.sh.num_active(), lane)) {
    float sum = 0;
    UZU_UNROLL(16)
    for (uint s = 0; s < ctx.sh.num_active(); ++s)
      sum += atomic_load_explicit(ctx.down_accum + s * mat.out_dim + base + lane, memory_order_relaxed);
    finish_down_output_block(ctx, sum, base + lane, base + lane, lane);
  }
}

// The batched down projection adds into one accumulator row per token. Every threadgroup clears its share when the
// kernel starts (and rotates MiraiS input in the same pass), long before the first consumer waits for it.
template <bool INT8>
METAL_FUNC void clear_down_accum(
    MoeCtx ctx,
    device BatchSync& sync,
    uint workers,
    uint simdgroups,
    uint worker,
    uint sg,
    uint lane
) {
  uint blocks = ctx.sh.batch * (ctx.sh.model_dim / 32u);
  for (uint block = worker * simdgroups + sg; block < blocks; block += workers * simdgroups)
    atomic_store_explicit(ctx.down_accum + size_t(block) * 32 + lane, 0.0f, memory_order_relaxed);
  if (ctx.sh.expert_format == MoeExpertFormat::MiraiS)
    rotate_mirai_s_input<INT8>(ctx, workers, simdgroups, worker, sg, lane);
  threadgroup_barrier(mem_flags::mem_device);
  if (sg == 0 && lane == 0)
    grid_publish(&sync.accum_cleared);
}

template <MoeMatmul MATMUL>
METAL_FUNC void run_down_projection(
    MoeCtx ctx,
    device BatchSync& sync,
    uint workers,
    uint simdgroups,
    uint worker,
    uint sg,
    uint lane
) {
  const MoeShape sh = ctx.sh;
  grid_wait(&sync.accum_cleared, workers, sg, lane);
  const bool tg_work = sh.expert_format == MoeExpertFormat::MiraiS;
  const uint block_rows = tg_work ? 128u : 16u;
  const uint n_tiles = div_ceil(sh.model_dim, block_rows);
  const uint chunks = sh.num_shared + ctx.routed_chunks();
  const uint end = chunks * n_tiles;
  const uint work_units = tg_work ? workers : workers * simdgroups;
  const uint work_id = tg_work ? worker : worker * simdgroups + sg;
  const uint step =
      tg_work ? (end >= workers * 32u ? min(n_tiles, 4u) : 1u) : clamp(end / (work_units * 8u), 1u, min(n_tiles, 4u));
  device atomic_uint* ready = nullptr;
  for_each_work(
      0,
      end,
      work_units,
      work_id,
      step,
      [&] {
        return tg_work ? steal_threadgroup_work(
                             &sync.down_queue,
                             reinterpret_cast<threadgroup uint*>(ctx.tgm),
                             step,
                             sg,
                             lane
                         )
                       : steal_simd_work(&sync.down_queue, step, lane);
      },
      [&](uint b, bool first) {
        if (tg_work && !first)
          threadgroup_barrier(mem_flags::mem_threadgroup);
        WorkChunk w = decode_work_chunk(b, n_tiles, ctx);
        if (sh.batch <= 8) {
          auto count = hidden_blocks_done(ctx, w);
          if (count != ready) {
            if (tg_work)
              grid_wait(count, sh.hidden_ready_blocks(), sg, lane);
            else
              simd_wait(count, sh.hidden_ready_blocks(), lane);
            ready = count;
          }
        }
        project_expert_block<MATMUL>(w, DownBlock{ctx, w.expert, w.block_idx * block_rows, block_rows, sg, lane});
      }
  );

  grid_barrier(&sync.output_ready, workers, sg, lane);

  uint model_blocks = sh.model_dim / 32u;
  uint total_out_blocks = sh.batch * model_blocks;
  for (uint blk = worker * simdgroups + sg; blk < total_out_blocks; blk += workers * simdgroups) {
    uint token = blk / model_blocks;
    uint col = (blk % model_blocks) * 32u + lane;
    size_t idx = size_t(token) * sh.model_dim + col;
    finish_down_output_block(ctx, atomic_load_explicit(ctx.down_accum + idx, memory_order_relaxed), idx, col, lane);
  }
}

template <MoeMatmul MATMUL>
METAL_FUNC void decode_token(MoeCtx ctx, uint workers, uint simdgroups, uint worker, uint simdgroup, uint lane) {
  const MoeShape sh = ctx.sh;
  uint active = sh.num_active();
  uint hidden_blocks = sh.hidden_blocks();
  device atomic_uint* input_ready = ctx.arrivals + (3 + active) * 16;
  const uint rotate_producers = min(workers, div_ceil(sh.model_dim / 128u, simdgroups));
  if (sh.expert_format == MoeExpertFormat::MiraiS && worker < rotate_producers) {
    rotate_mirai_s_input<is_mxu(MATMUL)>(ctx, rotate_producers, simdgroups, worker, simdgroup, lane);
    threadgroup_barrier(mem_flags::mem_device);
    if (simdgroup == 0 && lane == 0)
      grid_publish(input_ready);
  }

  uint shared_up = sh.num_shared * hidden_blocks;
  uint early_shared = (sh.num_shared > 0 && workers >= 2u * shared_up) ? shared_up : 0u;
  uint route_cap = workers - early_shared;
  uint route_workers = min(route_cap, div_ceil(sh.num_routed, 4u) + (sh.has_shared_gate ? 1u : 0u));
  auto project_up = [&](uint slot, uint expert, uint h_block) {
    WorkChunk single{slot, h_block / 32u, slot, 1, false};
    project_expert_block<MATMUL>(single, GateUpBlock{ctx, expert, h_block, simdgroup, lane});
    bool ready_to_publish = true;
    if (sh.expert_format == MoeExpertFormat::MiraiS)
      ready_to_publish = finish_mirai_s_gate_up<is_mxu(MATMUL)>(ctx, single, expert, h_block, simdgroup, lane);
    if (ready_to_publish) {
      threadgroup_barrier(mem_flags::mem_device);
      if (simdgroup == 0 && lane == 0)
        grid_publish(ctx.arrivals + (2 + slot) * 16);
    }
    // Keep SIMDgroups 1-3 from overwriting ctx.tgm before SIMDgroup 0 finishes GateUpBlock::activate / won flag.
    threadgroup_barrier(mem_flags::mem_threadgroup);
  };
  if (worker >= route_cap) {
    if (sh.expert_format == MoeExpertFormat::MiraiS)
      grid_wait(input_ready, rotate_producers, simdgroup, lane);
    uint b = worker - route_cap;
    uint slot = b / hidden_blocks;
    project_up(slot, slot, (b % hidden_blocks) * 32u);
  } else {
    uint readers = route_cap - route_workers;
    if (worker >= route_workers)
      read_ahead<MATMUL != MoeMatmul::SimdMat8x8x8>(
          ctx,
          ctx.arrivals,
          route_workers,
          worker - route_workers,
          readers,
          simdgroups,
          simdgroup,
          lane,
          early_shared == 0u
      );
    route_small_batch(ctx, ctx.arrivals + 16, route_cap, worker, simdgroup, lane);
  }
  grid_wait(ctx.arrivals + 16, 1, simdgroup, lane);
  if (sh.expert_format == MoeExpertFormat::MiraiS)
    grid_wait(input_ready, rotate_producers, simdgroup, lane);

  uint total_up = active * hidden_blocks;
  uint routed_up = total_up - early_shared;
  for (uint b = worker; b < routed_up; b += workers) {
    uint idx = early_shared + b;
    uint slot = idx / hidden_blocks;
    project_up(slot, ctx.expert_ids[slot], (idx % hidden_blocks) * 32u);
  }

  // The threadgroups that run out of up blocks first take the first slots, whose up blocks finish first.
  const bool tg_down = sh.expert_format == MoeExpertFormat::MiraiS;
  uint down_worker = (worker + workers - routed_up % workers) % workers;
  uint down_units = tg_down ? workers : workers * simdgroups;
  uint down_id = tg_down ? down_worker : down_worker * simdgroups + simdgroup;
  uint model_blocks = sh.model_dim / sh.down_block_width();
  uint total_down = active * model_blocks;
  uint down_step = total_down > down_units * 2u ? 2u : 1u;
  device atomic_uint* down_queue = ctx.arrivals + (2 + active) * 16;
  uint ready_slot = ~0u;
  for_each_work(
      0,
      total_down,
      down_units,
      down_id,
      down_step,
      [&] {
        return tg_down ? steal_threadgroup_work(
                             down_queue,
                             reinterpret_cast<threadgroup uint*>(ctx.tgm),
                             down_step,
                             simdgroup,
                             lane
                         )
                       : steal_simd_work(down_queue, down_step, lane);
      },
      [&](uint d, bool first) {
        if (tg_down && !first)
          threadgroup_barrier(mem_flags::mem_threadgroup);
        uint slot = d / model_blocks;
        if (slot != ready_slot) {
          if (tg_down)
            grid_wait(ctx.arrivals + (2 + slot) * 16, sh.hidden_ready_blocks(), simdgroup, lane);
          else
            simd_wait(ctx.arrivals + (2 + slot) * 16, sh.hidden_ready_blocks(), lane);
          ready_slot = slot;
        }
        uint block = (d % model_blocks + slot * 7u) % model_blocks;
        down_resident_block<MATMUL>(ctx, ctx.expert_ids[slot], slot, block, simdgroup, lane);
      }
  );
}

// `router_weights` are packed in 256-column stripes.
// Expert projections use MiraiM (affine U4 + H32), MiraiS (tail-biting trellis + H128), or Nvfp4 (16-weight scale
// groups). MXU devices read the 16-row weight tiles produced by MoePrepareExperts for MiraiM/Nvfp4.
template <uzu::moe::MoeMatmul MATMUL>
VARIANTS(
    MATMUL,
    MoeMatmul::Simd,
    MoeMatmul::SimdMat8x8x8,
    MoeMatmul::Mxu16x16x16,
    MoeMatmul::Mxu8x16x16
)
PERSISTENT
KERNEL(MoeMega)(
    const device bfloat* input,
    const constant uzu::moe::MoeWeights& weights,
    const device MoeTailBitingExpert* tb_up OPTIONAL(expert_format == MoeExpertFormat::MiraiS),
    const device MoeTailBitingExpert* tb_down OPTIONAL(expert_format == MoeExpertFormat::MiraiS),
    const constant uzu::moe::MoeScratch& scratch,
    device atomic_uint* counters,
    device bfloat* output,
    const device float* tree_node_weights OPTIONAL(tree_set != 0),
    device atomic_uint* tree_set_stats OPTIONAL(tree_set != 0),
    device atomic_uint* tree_set_scratch OPTIONAL(tree_set != 0),
    const constant float& tree_set_threshold OPTIONAL(tree_set != 0),
    const constant float& tree_set_mass_floor OPTIONAL(tree_set != 0),
    const constant uint& tree_set_min_size OPTIONAL(tree_set != 0),
    const constant uint& tree_set_max OPTIONAL(tree_set != 0),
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
    const bool group_routes SPECIALIZE,
    const uint router_parts SPECIALIZE,
    // The tree expert rule (`route_tree_set`): 0 off, 1 applied, 2 computed and counted without changing the routes.
    const uint tree_set SPECIALIZE,
    // The rule's form (`route_tree_set`): logarithmic gains, and a mass floor (mass_floor > 0).
    const bool tree_set_log_gain SPECIALIZE,
    const bool tree_set_floor SPECIALIZE,
    const bool tiled_weights AUTOSPECIALIZE(context.supports_mxu),
    threadgroup float* tgm THREADGROUP(MATMUL.tgm_floats(batch_dim, expert_format)),
    uint worker GROUPS(workers),
    uint lane THREADS(METAL_SIMD_SIZE),
    uint simdgroup THREADS(MOE_SIMDGROUPS)
) {
  constexpr uint MATRIX_SIDE = matrix_side(MATMUL);
  // `counters` arrives zeroed: one selection count per routed expert and the count of selected experts, the logits
  // of a split router, then the arrival counters on cache lines of their own.
  const size_t count_words = (num_routed_total_experts + 1 + 15) / 16 * 16;
  const size_t split_logit_words = router_parts > 1 ? (batch_dim * num_routed_total_experts + 15) / 16 * 16 : 0;
  device atomic_uint* arrivals = counters + count_words + split_logit_words;
  MoeCtx ctx{
      reinterpret_cast<const device uint4*>(input),
      &weights,
      tb_up,
      tb_down,
      router_parts > 1 ? reinterpret_cast<device atomic_float*>(counters + count_words) : scratch.logits,
      arrivals,
      counters,
      scratch.routed_work,
      scratch.grouped_pairs,
      scratch.expert_ids,
      scratch.expert_scores,
      scratch.hidden_output,
      scratch.rotated_input,
      reinterpret_cast<coherent(device) device float2*>(scratch.input_scales),
      reinterpret_cast<coherent(device) device float2*>(scratch.hidden_scales),
      scratch.up_gate_tmp,
      scratch.down_accum,
      output,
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
          group_routes,
          tiled_weights,
          expert_format,
          routing_mode,
          weight_scale,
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
  if (batch_dim == 1) {
    decode_token<MATMUL>(ctx, workers, MOE_SIMDGROUPS, worker, simdgroup, lane);
    return;
  }

  uint router_side = batch_dim <= 4 && router_parts == 1 ? 1u : MATRIX_SIDE;
  uint row_tiles = div_ceil(num_routed_total_experts, router_side);
  uint panels = router_side > 1 && batch_dim > router_side ? 2u : 1u;
  uint token_tiles = div_ceil(batch_dim, router_side * panels);
  uint tiles = router_side == 1 ? div_ceil(num_routed_total_experts, 4u) + (has_shared_gate ? 1u : 0u)
                                : div_ceil(row_tiles, 4u) * token_tiles;
  RouterSchedule rs{workers, row_tiles, token_tiles, tiles, router_parts};
  auto& sync = *reinterpret_cast<device BatchSync*>(arrivals + (router_side == 1 ? batch_dim : token_tiles) * 16);
  clear_down_accum<is_mxu(MATMUL)>(ctx, sync, workers, MOE_SIMDGROUPS, worker, simdgroup, lane);
  uint free_begin = tiles * router_parts;
  uint activators = router_side == 1 ? 0u : min(workers, div_ceil(batch_dim, MOE_SIMDGROUPS));
  uint free_end = workers - activators;
  // The scalar router can overlap the entire shared gate/up projection when enough MXU threadgroups are idle.
  uint idle = free_end - min(free_begin, free_end);
  uint shared_blocks = num_shared_experts * ctx.sh.hidden_blocks();
  bool project_shared = router_side > 1 || (MATMUL == MoeMatmul::Mxu16x16x16 && idle >= shared_blocks);
  uint shared_done = project_shared ? min(idle, shared_blocks) : 0u;
  auto gate_up = [&](WorkChunk w) {
    uint h_block = w.block_idx * 32u;
    project_expert_block<MATMUL>(w, GateUpBlock{ctx, w.expert, h_block, simdgroup, lane});
    bool ready_to_publish = true;
    if (expert_format == MoeExpertFormat::MiraiS)
      ready_to_publish = finish_mirai_s_gate_up<is_mxu(MATMUL)>(ctx, w, w.expert, h_block, simdgroup, lane);
    if (batch_dim <= 8 && ready_to_publish) {
      threadgroup_barrier(mem_flags::mem_device);
      if (simdgroup == 0 && lane == 0)
        grid_publish(hidden_blocks_done(ctx, w));
    }
  };
  TreeSet ts{};
  if (tree_set != 0)
    ts = TreeSet{
        tree_node_weights,
        tree_set_stats,
        tree_set_scratch,
        tree_set_threshold,
        tree_set_mass_floor,
        tree_set_min_size,
        tree_set_max,
        tree_set_log_gain,
        tree_set_floor,
        tree_set == 1
    };
  if (worker >= free_begin && worker < free_begin + shared_done) {
    if (expert_format == MoeExpertFormat::MiraiS)
      grid_wait(&sync.accum_cleared, workers, simdgroup, lane);
    WorkChunk w = decode_shared_work(worker - free_begin, ctx.sh.hidden_blocks(), batch_dim);
    gate_up(w);
  } else {
    if (router_side == 1) {
      uint readers = workers - min(workers, free_begin);
      if (worker >= free_begin)
        read_ahead<MATMUL != MoeMatmul::SimdMat8x8x8>(
            ctx,
            arrivals,
            free_begin,
            worker - free_begin,
            readers,
            MOE_SIMDGROUPS,
            simdgroup,
            lane
        );
      route_small_batch(ctx, &sync.pairs_ready, workers, worker, simdgroup, lane);
    } else {
      route_matrix_batch<MATRIX_SIDE>(ctx, sync, rs, worker, simdgroup, lane, tree_set != 0, ts);
    }
  }
  const uint routes_expected = batch_dim + (tree_set != 0 && has_shared_gate ? 1u : 0u);
  if (tree_set != 0 && worker != workers - 1 && worker % TREE_SET_PREFETCH_STRIDE == 0)
    prefetch_tree_set(
        ctx,
        ts,
        &sync.pairs_ready,
        routes_expected,
        (worker / TREE_SET_PREFETCH_STRIDE) * MOE_SIMDGROUPS + simdgroup,
        ((workers - 2) / TREE_SET_PREFETCH_STRIDE + 1) * MOE_SIMDGROUPS,
        simdgroup,
        lane
    );
  grid_wait(&sync.pairs_ready, routes_expected, simdgroup, lane);
  if (expert_format == MoeExpertFormat::MiraiS)
    grid_wait(&sync.accum_cleared, workers, simdgroup, lane);

  for_each_expert_block(
      ctx,
      ctx.sh.hidden_blocks(),
      shared_done,
      &sync.gate_up_queue,
      workers,
      worker,
      simdgroup,
      lane,
      gate_up
  );

  if (batch_dim > 8)
    grid_barrier(&sync.hidden_ready, workers, simdgroup, lane);

  run_down_projection<MATMUL>(ctx, sync, workers, MOE_SIMDGROUPS, worker, simdgroup, lane);
}
