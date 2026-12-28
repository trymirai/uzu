#include "../common/mega.h"
#include "../generated/matmul.h"
#include "../generated/trie.h"
#include "moe_common.h"

// Unified non-persistent staged MoE kernels: pre-M3 (all batches) and M3+ prefill (b > 32).
// Zero grid barriers or grid waits: stages communicate strictly across Metal dispatch boundaries.

using uzu::matmul::MetalMatmul;

constexpr bool staged_is_mxu(MetalMatmul matmul) {
  return matmul == MetalMatmul::Mxu16x16x16 || matmul == MetalMatmul::Mxu8x16x16;
}

struct StagedChunk {
  uint expert, pair_start, count;
};

struct StagedSync {
  alignas(64) atomic_uint chunk_count;
  alignas(64) atomic_uint gate_up_queue;
  alignas(64) atomic_uint down_queue;
};
static_assert(sizeof(StagedSync) == 3 * 64);

// Byte offset within a 64-byte group storing {slice0[cy], slice1[cy]} as four uint4 packets for 128-bit loads.
METAL_FUNC uint interleave_u4_offset(uint c) { return ((c >> 3u) & 3u) * 16u + (c >> 5u) * 8u + (c & 7u); }

METAL_FUNC float4 unpack_zp4(ushort zp2) {
  return float4(float(zp2 & 15u), float((zp2 >> 4u) & 15u), float((zp2 >> 8u) & 15u), float(zp2 >> 12u));
}

template <uint N>
METAL_FUNC void store_accum(
    device atomic_float* accum,
    bool grouped,
    uint2 pair,
    uint h_row,
    uint model_dim,
    uint col,
    vec<float, N> v
) {
  auto dst = accum + size_t(grouped ? pair.x : h_row) * model_dim + col;
  UZU_UNROLL(full)
  for (uint j = 0; j < N; ++j) {
    if (grouped)
      atomic_fetch_add_explicit(dst + j, v[j], memory_order_relaxed);
    else
      atomic_store_explicit(dst + j, v[j], memory_order_relaxed);
  }
}

template <uint PER_LANE>
METAL_FUNC void prepare_input_group(
    const device bfloat* input,
    const device uint* up_input_signs,
    device uchar* prepared_input,
    device float2* input_scales,
    device float* accum,
    uint model_dim,
    bool int8_mxu,
    bool zero_accum,
    uint batch_dim,
    uint lane,
    uint idx
) {
  constexpr uint GROUP_SIZE = METAL_SIMD_SIZE * PER_LANE;
  const uint groups_per_row = model_dim / GROUP_SIZE;
  if (idx >= batch_dim * groups_per_row)
    return;
  const uint token = idx / groups_per_row;
  const uint g = idx % groups_per_row;
  const uint c = lane * PER_LANE;
  const uint col = g * GROUP_SIZE + c;
  const size_t base = size_t(token) * model_dim + col;

  if (zero_accum)
    *reinterpret_cast<device vec<float, PER_LANE>*>(accum + base) = vec<float, PER_LANE>(0.0f);

  vec<float, PER_LANE> v = vec<float, PER_LANE>(*reinterpret_cast<const device vec<bfloat, PER_LANE>*>(input + base));
  if constexpr (PER_LANE == 4u) {
    v = hadamard::apply_signs(v, up_input_signs, col);
    v = hadamard::simdgroup_transform_vector(ushort(lane), v, GROUP_SIZE);
  }

  if (!int8_mxu) {
    *reinterpret_cast<device vec<bfloat, PER_LANE>*>(reinterpret_cast<device bfloat*>(prepared_input) + base) =
        vec<bfloat, PER_LANE>(v);
    return;
  }

  const auto qg = quantize_simd_group<PER_LANE>(v);
  const size_t dst_off = PER_LANE == 2u ? (size_t(token) * model_dim + g * GROUP_SIZE + interleave_u4_offset(c)) : base;
  *reinterpret_cast<device vec<int8_t, PER_LANE>*>(reinterpret_cast<device int8_t*>(prepared_input) + dst_off) = qg.q;
  if (lane == 0u)
    input_scales[idx] = qg.scale;
}

// Prepare input activations for GateUp (MiraiM: G_A=64 uint4-interleaved INT8; MiraiS: up_input_signs + H128 +
// optional G_A=128 contiguous INT8 or BF16) and optionally zero down_accum in one pass.
KERNEL(MoePrepareInput)(
    const device bfloat* input,
    const device uint* up_input_signs OPTIONAL(format == MoeExpertFormat::MiraiS),
    device uchar* prepared_input,
    device float2* input_scales OPTIONAL(int8_mxu),
    device float* accum OPTIONAL(zero_accum),
    const uint model_dim SPECIALIZE,
    const uzu::moe::MoeExpertFormat format SPECIALIZE,
    const bool int8_mxu SPECIALIZE,
    const bool zero_accum SPECIALIZE,
    const constant uint& batch_dim,
    uint lane THREADS(METAL_SIMD_SIZE),
    uint sg THREADS(4),
    uint tg GROUPS(if format == MoeExpertFormat::MiraiS {
      (batch_dim * (model_dim / 128)).div_ceil(4)
    } else {(batch_dim * (model_dim / 64)).div_ceil(4)})
) {
  const uint idx = tg * 4u + sg;
  if (format == MoeExpertFormat::MiraiS) {
    prepare_input_group<4u>(
        input,
        up_input_signs,
        prepared_input,
        input_scales,
        accum,
        model_dim,
        int8_mxu,
        zero_accum,
        batch_dim,
        lane,
        idx
    );
  } else {
    prepare_input_group<2u>(
        input,
        up_input_signs,
        prepared_input,
        input_scales,
        accum,
        model_dim,
        int8_mxu,
        zero_accum,
        batch_dim,
        lane,
        idx
    );
  }
}

template <uzu::matmul::MetalMatmul MATMUL>
VARIANTS(MATMUL, MetalMatmul::SimdMat8x8x8, MetalMatmul::Mxu16x16x16, MetalMatmul::Mxu8x16x16)
KERNEL(MoeRouterLogits)(
    const device uint4* input,
    const device uint4* router_weights,
    const device bfloat* router_bias OPTIONAL(has_router_bias),
    device float* logits,
    const uint model_dim SPECIALIZE,
    const uint num_routed SPECIALIZE,
    const bool has_router_bias SPECIALIZE,
    const constant uint& batch_dim,
    uint lane THREADS(METAL_SIMD_SIZE),
    uint expert_tile GROUPS(MATMUL.router_expert_tiles(num_routed)),
    uint token_tile GROUPS(MATMUL.router_token_tiles(batch_dim))
) {
  constexpr bool MXU = staged_is_mxu(MATMUL);
  constexpr uint SIDE = MXU ? 16u : 8u;
  ushort2 cell = lane_cell(lane);

  uint row = expert_tile * SIDE;
  if (row >= num_routed)
    return;
  uint max_panels = (MXU && batch_dim <= 128u) ? 1u : 2u;
  uint token = token_tile * (max_panels * SIDE);
  uint live = min(max_panels * SIDE, batch_dim - token);
  uint panels = live > SIDE ? 2u : 1u;
  constexpr uint block_cols = MXU ? 64u : 32u;
  uint blocks = div_ceil(model_dim, block_cols);
  Tile<SIDE> sums[2] = {};
  for (uint block = 0; block < blocks; ++block) {
    uint k = block * block_cols, stripe = k / 256u;
    uint packets = stripe_columns(model_dim, stripe) / 8u;
    auto w = [&](uint r, uint pkt) {
      uint expert = min(row + r, num_routed - 1u);
      return model_dim % 256 == 0 || pkt < packets
                 ? load_cache_control<CachePolicy::BypassL1L2>(
                       router_weights + stripe * 32u * num_routed + expert * packets + pkt
                   )
                 : uint4(0);
    };
    auto x = [&](uint t, uint pkt) {
      uint tok = token + min(t, live - 1u);
      return model_dim % 256 == 0 || pkt < packets ? input[size_t(tok) * (model_dim / 8u) + stripe * 32u + pkt]
                                                   : uint4(0);
    };
    router_mma(x, w, (k % 256u) / 8u + cell.y, panels, lane, sums);
  }

  constexpr uint span = SIDE / 4u;
  UZU_UNROLL(full)
  for (uint p = 0; p < 2; ++p) {
    if (p >= panels)
      break;
    UZU_UNROLL(full)
    for (uint i = 0; i < SIDE * SIDE / 32u; ++i) {
      uint t = p * SIDE + cell.x + (i / span) * 8u;
      uint expert = row + cell.y * span + i % span;
      if (t < live && expert < num_routed) {
        float bias = has_router_bias ? float(router_bias[expert]) : 0.0f;
        logits[size_t(token + t) * num_routed + expert] = sums[p][i] + bias;
      }
    }
  }
}

KERNEL(MoeSelectExperts)(
    const device uint4* input,
    const constant uzu::moe::MoeWeights& weights,
    device atomic_float* logits,
    device uint* expert_ids,
    device float* expert_scores,
    device uint* routes OPTIONAL(record_routes),
    device atomic_uint* sync_raw OPTIONAL(record_routes),
    const uint model_dim SPECIALIZE,
    const uint num_shared SPECIALIZE,
    const uint num_routed SPECIALIZE,
    const uint num_routed_active SPECIALIZE,
    const bool has_shared_gate SPECIALIZE,
    const uzu::moe::MoeRoutingMode routing_mode SPECIALIZE,
    const float weight_scale SPECIALIZE,
    const bool record_routes SPECIALIZE,
    const constant uint& batch_dim,
    uint lane THREADS(METAL_SIMD_SIZE),
    uint sg THREADS(4),
    uint token_group GROUPS(batch_dim.div_ceil(4))
) {
  uint token = token_group * 4u + sg;
  if (token >= batch_dim)
    return;
  uint base = token * (num_shared + num_routed_active);
  if (num_shared > 0) {
    auto x = input + size_t(token) * (model_dim / 8u);
    float score = has_shared_gate ? sigmoid(shared_gate_logit(x, weights, model_dim, lane)) : 1.0f;
    for (uint slot = lane; slot < num_shared; slot += 32u) {
      expert_ids[base + slot] = slot;
      expert_scores[base + slot] = score;
    }
  }
  device atomic_uint* counts = record_routes ? (sync_raw + sizeof(StagedSync) / sizeof(atomic_uint)) : nullptr;
  MoeRouter router{num_shared, num_routed, num_routed_active, routing_mode, weight_scale, weights.expert_bias};
  router.select(
      logits + size_t(token) * num_routed,
      expert_ids + base,
      expert_scores + base,
      lane,
      [&](uint slot, uint expert) {
        if (record_routes) {
          uint pos = atomic_fetch_add_explicit(counts + expert, 1u, memory_order_relaxed);
          routes[size_t(expert) * batch_dim + pos] = (token << 8) | slot;
        }
      }
  );
}

struct TreeSetStagedTgm {
  float red_val[4];
  uint red_idx[4];
  float gain_val[4];
  uint in_s_mask[8];
};

KERNEL(MoeSelectTreeSet)(
    const device uint4* input,
    const constant uzu::moe::MoeWeights& weights,
    const device float* logits,
    const device uzu::trie::TrieNode* trie,
    device float* tree_scratch,
    device uint* expert_ids,
    device float* expert_scores,
    device uint* routes,
    device atomic_uint* sync_raw,
    const uint model_dim SPECIALIZE,
    const uint num_shared SPECIALIZE,
    const uint num_routed SPECIALIZE,
    const uint num_routed_active SPECIALIZE,
    const bool has_shared_gate SPECIALIZE,
    const float weight_scale SPECIALIZE,
    const float mass_floor SPECIALIZE,
    const constant uint& batch_dim,
    threadgroup TreeSetStagedTgm& st,
    uint lane THREADS(METAL_SIMD_SIZE),
    uint sg THREADS(4),
    uint group GROUPS(1)
) {
  (void)group;
  constexpr float KAPPA = 1e-3f;
  const uint tid = sg * 32u + lane;
  const uint N = batch_dim;
  const uint E = num_routed;
  const uint K = num_routed_active;
  const uint k_eff = min(K, E);
  const uint num_active = num_shared + K;

  if (num_shared > 0u && has_shared_gate) {
    for (uint token = sg; token < N; token += 4u) {
      auto x = input + size_t(token) * (model_dim / 8u);
      float score = sigmoid(shared_gate_logit(x, weights, model_dim, lane));
      uint base = token * num_active;
      for (uint slot = lane; slot < num_shared; slot += 32u) {
        expert_ids[base + slot] = slot;
        expert_scores[base + slot] = score;
      }
    }
  }

  device float* values = tree_scratch;
  device float* w_node = values + size_t(N) * E;
  device float* kept_mass = w_node + N;
  device float* inv_k = kept_mass + N;
  device float* best_k = inv_k + N;

  // Step 0: initialize node weights (square roots of the reach) and per-node top-K tracking state.
  float local_w_sum = 0.0f;
  for (uint n = tid; n < N; n += 128u) {
    float w = trie[n].acceptance_probability;
    w = (isfinite(w) && w > 0.0f) ? sqrt(w) : 0.0f;
    w_node[n] = w;
    kept_mass[n] = 0.0f;
    inv_k[n] = 1.0f / KAPPA;
    device float* bk = best_k + size_t(n) * k_eff;
    for (uint i = 0u; i < k_eff; ++i)
      bk[i] = 0.0f;
    local_w_sum += w;
  }
  float sg_w_sum = simd_sum(local_w_sum);
  if (lane == 0u)
    st.red_val[sg] = sg_w_sum;
  if (tid < 8u)
    st.in_s_mask[tid] = 0u;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float w_total = st.red_val[0] + st.red_val[1] + st.red_val[2] + st.red_val[3];
  if (w_total <= 0.0f) {
    for (uint n = tid; n < N; n += 128u)
      w_node[n] = 1.0f;
    w_total = float(N);
  }
  const float w_target = mass_floor * w_total;

  // Step 1: compute per-node normalized expert values v[n, e] = exp(s - max_s) / own_top_k_exp_sum.
  for (uint n = sg; n < N; n += 4u) {
    const device float* row_logits = logits + size_t(n) * E;
    float held[8];
    float local_max = -INFINITY;
    UZU_UNROLL(full)
    for (uint i = 0u; i < 8u; ++i) {
      uint e = i * 32u + lane;
      float s = e < E ? row_logits[e] : -INFINITY;
      held[i] = s;
      local_max = max(local_max, s);
    }
    float row_max = simd_max(local_max);
    float own_exp_sum = 0.0f;
    for (uint rank = 0u; rank < k_eff; ++rank) {
      Logit best = Logit::LOWEST;
      UZU_UNROLL(full)
      for (uint i = 0u; i < 8u; ++i)
        best = held[i] > best.value ? Logit{held[i], i * 32u + lane} : best;
      Logit winner = SimdReduceMaxLogit::simd_reduce(best);
      if (winner.value > -INFINITY)
        own_exp_sum += exp(winner.value - row_max);
      UZU_UNROLL(full)
      for (uint i = 0u; i < 8u; ++i)
        held[i] = (i * 32u + lane == winner.index) ? -INFINITY : held[i];
    }
    float inv_own = own_exp_sum > 0.0f ? (1.0f / own_exp_sum) : 0.0f;
    device float* row_values = values + size_t(n) * E;
    UZU_UNROLL(full)
    for (uint i = 0u; i < 8u; ++i) {
      uint e = i * 32u + lane;
      if (e < E)
        row_values[e] = exp(row_logits[e] - row_max) * inv_own;
    }
  }
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

  // Step 2: greedy log-utility expert set growth across all N nodes.
  const uint e0 = tid;
  const uint e1 = tid + 128u;
  const bool has0 = e0 < E;
  const bool has1 = e1 < E;
  bool in_s0 = false;
  bool in_s1 = false;
  uint s_size = 0u;
  float weighted_k = 0.0f;

  while (k_eff > 0u && (s_size == 0u || weighted_k < w_target)) {
    float d0 = 0.0f;
    float d1 = 0.0f;
    const bool eval0 = has0 && !in_s0;
    const bool eval1 = has1 && !in_s1;
    if (eval0 || eval1) {
      for (uint n = 0u; n < N; ++n) {
        float theta = best_k[size_t(n) * k_eff];
        float wn = w_node[n];
        float ik = inv_k[n];
        const device float* row_values = values + size_t(n) * E;
        if (eval0) {
          float gain = row_values[e0] - theta;
          if (gain > 0.0f)
            d0 = fma(wn, log2(fma(gain, ik, 1.0f)), d0);
        }
        if (eval1) {
          float gain = row_values[e1] - theta;
          if (gain > 0.0f)
            d1 = fma(wn, log2(fma(gain, ik, 1.0f)), d1);
        }
      }
    }

    Logit local_best = {0.0f, 0xffffffffu};
    if (d0 > local_best.value)
      local_best = {d0, e0};
    if (d1 > local_best.value)
      local_best = {d1, e1};
    Logit sg_best = SimdReduceMaxLogit::simd_reduce(local_best);
    if (lane == 0u) {
      st.red_val[sg] = sg_best.value;
      st.red_idx[sg] = sg_best.index;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float best_d = 0.0f;
    uint best_e = 0xffffffffu;
    UZU_UNROLL(full)
    for (uint g = 0u; g < 4u; ++g) {
      float rv = st.red_val[g];
      uint ri = st.red_idx[g];
      if (rv > best_d || (rv == best_d && ri < best_e)) {
        best_d = rv;
        best_e = ri;
      }
    }
    if (best_e == 0xffffffffu || best_d <= 0.0f)
      break;

    if (e0 == best_e)
      in_s0 = true;
    else if (e1 == best_e)
      in_s1 = true;
    if (tid == 0u)
      st.in_s_mask[best_e >> 5u] |= (1u << (best_e & 31u));
    s_size += 1u;

    float local_w_gain = 0.0f;
    for (uint n = tid; n < N; n += 128u) {
      float c = values[size_t(n) * E + best_e];
      device float* bk = best_k + size_t(n) * k_eff;
      float gain = max(c - bk[0], 0.0f);
      if (gain > 0.0f) {
        for (uint i = 0u; i < k_eff; ++i) {
          float next = (i + 1u < k_eff) ? bk[i + 1u] : INFINITY;
          bk[i] = max(bk[i], min(next, c));
        }
        float km = kept_mass[n] + gain;
        kept_mass[n] = km;
        inv_k[n] = 1.0f / max(km, KAPPA);
        local_w_gain = fma(w_node[n], gain, local_w_gain);
      }
    }
    float sg_gain = simd_sum(local_w_gain);
    if (lane == 0u)
      st.gain_val[sg] = sg_gain;
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    weighted_k += st.gain_val[0] + st.gain_val[1] + st.gain_val[2] + st.gain_val[3];
  }

  // Step 3: route each token to its top-min(K, s_size) experts inside S and record grouped routes.
  device atomic_uint* counts = sync_raw + sizeof(StagedSync) / sizeof(atomic_uint);
  const uint k_actual = min(k_eff, s_size);
  for (uint n = sg; n < N; n += 4u) {
    auto ids = expert_ids + size_t(n) * num_active;
    auto scores = expert_scores + size_t(n) * num_active;
    if (num_shared > 0u && !has_shared_gate) {
      SPECIALIZED_STRIDED_FOR(uint, s, lane, 32u, num_shared) {
        ids[s] = s;
        scores[s] = 1.0f;
      }
    }
    const device float* row_logits = logits + size_t(n) * E;
    float held[8];
    UZU_UNROLL(full)
    for (uint i = 0u; i < 8u; ++i) {
      uint e = i * 32u + lane;
      bool allowed = e < E && ((st.in_s_mask[e >> 5u] >> (e & 31u)) & 1u) != 0u;
      held[i] = allowed ? row_logits[e] : -INFINITY;
    }

    uint winner_id = 0u;
    float winner_key = -INFINITY;
    for (uint rank = 0u; rank < k_actual; ++rank) {
      Logit best = Logit::LOWEST;
      UZU_UNROLL(full)
      for (uint i = 0u; i < 8u; ++i)
        best = held[i] > best.value ? Logit{held[i], i * 32u + lane} : best;
      Logit winner = SimdReduceMaxLogit::simd_reduce(best);
      if (lane == rank) {
        winner_id = winner.index;
        winner_key = winner.value;
      }
      UZU_UNROLL(full)
      for (uint i = 0u; i < 8u; ++i)
        held[i] = (i * 32u + lane == winner.index) ? -INFINITY : held[i];
    }

    float max_score = simd_max(lane < k_actual ? winner_key : -INFINITY);
    float w = lane < k_actual ? exp(winner_key - max_score) : 0.0f;
    float w_sum = simd_sum(w);
    if (lane < k_actual) {
      uint slot = num_shared + lane;
      ids[slot] = num_shared + winner_id;
      scores[slot] = w_sum > 0.0f ? (w * weight_scale / w_sum) : 0.0f;
      uint pos = atomic_fetch_add_explicit(counts + winner_id, 1u, memory_order_relaxed);
      routes[size_t(winner_id) * N + pos] = (n << 8) | slot;
    } else if (lane < K) {
      uint slot = num_shared + lane;
      ids[slot] = 0xffffffffu;
      scores[slot] = 0.0f;
    }
  }
}

// Emits <= `chunk_size` StagedChunk descriptors from the per-expert counts recorded by MoeSelectExperts.
KERNEL(MoeGroupExperts)(
    device uint* chunks_raw,
    device atomic_uint* sync_raw,
    const uint num_shared SPECIALIZE,
    const uint num_routed SPECIALIZE,
    const uint chunk_size SPECIALIZE,
    const constant uint& batch_dim,
    uint lane THREADS(METAL_SIMD_SIZE),
    uint sg THREADS(4),
    uint expert_group GROUPS(num_routed.div_ceil(4))
) {
  uint expert = expert_group * 4u + sg;
  if (expert >= num_routed)
    return;
  auto& sync = *reinterpret_cast<device StagedSync*>(sync_raw);
  device atomic_uint* counts = sync_raw + sizeof(StagedSync) / sizeof(atomic_uint);
  uint count = atomic_load_explicit(counts + expert, memory_order_relaxed);
  if (count == 0)
    return;
  uint num_chunks = div_ceil(count, chunk_size);
  uint chunk_base = 0;
  if (lane == 0)
    chunk_base = atomic_fetch_add_explicit(&sync.chunk_count, num_chunks, memory_order_relaxed);
  chunk_base = simd_broadcast_first(chunk_base);
  uint list_base = expert * batch_dim;
  device StagedChunk* chunks = reinterpret_cast<device StagedChunk*>(chunks_raw);
  for (uint i = lane; i < num_chunks; i += 32u) {
    chunks[chunk_base + i] =
        StagedChunk{num_shared + expert, list_base + i * chunk_size, min(chunk_size, count - i * chunk_size)};
  }
}

METAL_FUNC WorkChunk decode_staged_chunk(
    uint b,
    uint blocks,
    const device uint* routes,
    const device StagedChunk* chunks,
    uint num_shared,
    uint num_active,
    uint batch_dim,
    uint chunk_size,
    bool grouped
) {
  if (!grouped) {
    uint work = b / blocks;
    return WorkChunk{routes[work], b % blocks, ((work / num_active) << 8) | (work % num_active), 1, false};
  }
  uint shared_chunks = div_ceil(batch_dim, chunk_size);
  uint shared_blocks = num_shared * shared_chunks * blocks;
  if (b < shared_blocks) {
    uint ec = b / blocks;
    uint tok = (ec % shared_chunks) * chunk_size;
    uint expert = ec / shared_chunks;
    return WorkChunk{expert, b % blocks, (tok << 8) | expert, min(chunk_size, batch_dim - tok), false};
  }
  uint rel = b - shared_blocks;
  StagedChunk chunk = chunks[rel / blocks];
  return WorkChunk{chunk.expert, rel % blocks, chunk.pair_start, chunk.count, true};
}

template <typename InputRow, typename Store>
METAL_FUNC void project_panel(
    WorkChunk w,
    const device uint* routes,
    ExpertSlice mat,
    const device uint4* input,
    uint row,
    uint lane,
    InputRow input_row,
    Store store
) {
  if (w.chunk_m == 1) {
    uint2 pair = w.token_slot(routes, 0);
    auto x = input + size_t(input_row(pair)) * mat.row_u32_stride;
    if (mat.expert_format == MoeExpertFormat::MiraiM) {
      project_dot_rows<1, 4, 4, CachePolicy::Cached>(
          mat,
          x,
          [](uint) { return 0u; },
          row,
          16,
          lane,
          [&](uint, uint r, float v) { store(0u, r - row, v); }
      );
      return;
    }
    uint k_lane = lane % 8, first_row = lane / 8;
    float4 values = 0;
    for (uint packet = k_lane; packet < mat.row_u32_stride; packet += 8) {
      BF16x8 a = as_type<BF16x8>(x[packet]);
      float4 lo = float4(a.lo), hi = float4(a.hi);
      UZU_UNROLL(full)
      for (uint j = 0; j < 4; ++j) {
        uint r = row + first_row + j * 4;
        uint word = mat.w[r * mat.row_u32_stride + packet];
        F16x8 b = mat.unpack<false>(word, 0, r, packet);
        values[j] += dot(lo, float4(b.lo)) + dot(hi, float4(b.hi));
      }
    }
    UZU_UNROLL(full)
    for (uint step = 1; step < 8; step *= 2)
      values += simd_shuffle_xor(values, step);
    if (k_lane == 0) {
      UZU_UNROLL(full)
      for (uint j = 0; j < 4; ++j)
        store(0u, first_row + j * 4, values[j] * mat.global_scale);
    }
    return;
  }

  project_simd8(routes, w, mat, input, row, 0u, w.chunk_m, lane, input_row, [&](uint t, uint col, float2 v) {
    store(t, col, v.x);
    store(t, col + 1, v.y);
  });
}

// L1-cached W4A8 NAX 32x32 projection (PANELS=1,2, R=2 -> 16 igemm16x16x16<true, false> per 64-col group) for
// staged MiraiM prefill (64-aligned dims). Uses unsigned weight nibbles directly with igemm<true, false> and
// FP32 zero-point correction (offloading integer ALU onto idle FP32 pipes) with plain L1-cached uint4 activations.
template <uint PANELS, bool FUSED_FP, typename InputRow, typename Store>
METAL_FUNC void project_nax_int8_32x32_l1(
    uint batch,
    WorkChunk w,
    const device uint* routes,
    ExpertSlice mat,
    const device uint4* q_input_u4,
    const device float2* q_scales,
    uint row0,
    uint lane,
    InputRow input_row,
    Store store
) {
  ushort2 cell = lane_cell(lane);
  auto token_row = [&](uint p, uint h) { return p * 16 + cell.x + h * 8; };
  const uint groups = mat.in_dim / 64u;
  const uint u4_stride = groups * 4u;
  uint base_in[PANELS][2];
  UZU_UNROLL(full)
  for (uint h = 0; h < 2; ++h) {
    UZU_UNROLL(full)
    for (uint p = 0; p < PANELS; ++p) {
      auto pair = w.token_slot(routes, min(token_row(p, h), w.chunk_m - 1));
      base_in[p][h] = input_row(pair) * u4_stride + cell.y;
    }
  }

  // Keep routed weights BypassL1L2 so streaming 325+ MB does not thrash GPU L2 activations (SLC still caches
  // concurrent multi-chunk experts); cache shared weights in L2 (BypassL1).
  const bool cache_l2 = !w.grouped && batch > 32u;

  const device uint* tile_ptr = mat.w + size_t(row0) * 8u;
  const size_t tile_step = size_t(8) * mat.out_dim;
  const device uchar* zp_ptr = mat.zp + (row0 + cell.y * 4u) / 2u;
  const uint zp_step = mat.out_dim / 2u;
  const device bfloat* sc_ptr = mat.affine_scales() + row0 + cell.y * 4u;
  const uint sc_step = mat.out_dim;

  Tile<16> sums0[PANELS] = {};
  Tile<16> sums1[PANELS] = {};

  UZU_UNROLL(1)
  for (uint g = 0; g < groups; ++g, tile_ptr += tile_step, zp_ptr += zp_step, sc_ptr += sc_step) {
    uint4 a0[PANELS], a1[PANELS];
    uint g4 = g * 4u;
    UZU_UNROLL(full)
    for (uint p = 0; p < PANELS; ++p) {
      a0[p] = q_input_u4[base_in[p][0] + g4];
      a1[p] = q_input_u4[base_in[p][1] + g4];
    }

    auto run_row_tile = [&](uint r, thread Tile<16>(&acc)[PANELS]) {
      const device uint* r_tile = tile_ptr + r * 128u;
      uint4 words =
          cache_l2 ? load_cache_control<CachePolicy::BypassL1>(reinterpret_cast<const device uint4*>(r_tile) + lane)
                   : load_cache_control<CachePolicy::BypassL1L2>(reinterpret_cast<const device uint4*>(r_tile) + lane);

      float4 zp4 = unpack_zp4(*reinterpret_cast<const device ushort*>(zp_ptr + r * 8u));
      I32x8 prod[PANELS];
      {
        uint b0_lo = words.x & 0x0F0F0F0Fu;
        uint b1_lo = words.y & 0x0F0F0F0Fu;
        UZU_UNROLL(full)
        for (uint p = 0; p < PANELS; ++p)
          prod[p] = igemm16x16x16<true, false>(uint2(a0[p].x, a1[p].x), uint2(b0_lo, b1_lo), I32x8(0));
        uint b0_hi = (words.x >> 4u) & 0x0F0F0F0Fu;
        uint b1_hi = (words.y >> 4u) & 0x0F0F0F0Fu;
        UZU_UNROLL(full)
        for (uint p = 0; p < PANELS; ++p)
          prod[p] = igemm16x16x16<true, false>(uint2(a0[p].y, a1[p].y), uint2(b0_hi, b1_hi), prod[p]);
      }
      {
        uint b0_lo = words.z & 0x0F0F0F0Fu;
        uint b1_lo = words.w & 0x0F0F0F0Fu;
        UZU_UNROLL(full)
        for (uint p = 0; p < PANELS; ++p)
          prod[p] = igemm16x16x16<true, false>(uint2(a0[p].z, a1[p].z), uint2(b0_lo, b1_lo), prod[p]);
        uint b0_hi = (words.z >> 4u) & 0x0F0F0F0Fu;
        uint b1_hi = (words.w >> 4u) & 0x0F0F0F0Fu;
        if constexpr (!FUSED_FP) {
          UZU_UNROLL(full)
          for (uint p = 0; p < PANELS; ++p)
            prod[p] = igemm16x16x16<true, false>(uint2(a0[p].w, a1[p].w), uint2(b0_hi, b1_hi), prod[p]);
        }
        float4 w_scale = float4(*reinterpret_cast<const device bfloat4*>(sc_ptr + r * 16u));
        UZU_UNROLL(full)
        for (uint p = 0; p < PANELS; ++p) {
          float2 sa0 = q_scales[(base_in[p][0] >> 2u) + g];
          float2 sa1 = q_scales[(base_in[p][1] >> 2u) + g];
          if constexpr (FUSED_FP) {
            F32x8 fp = igemm16x16x16_fp<true, false>(uint2(a0[p].w, a1[p].w), uint2(b0_hi, b1_hi), prod[p]);
            acc[p].lo = fma(w_scale * sa0.x, fma(zp4, sa0.y, fp.lo), acc[p].lo);
            acc[p].hi = fma(w_scale * sa1.x, fma(zp4, sa1.y, fp.hi), acc[p].hi);
          } else {
            acc[p].lo = fma(w_scale * sa0.x, fma(zp4, sa0.y, float4(prod[p].lo)), acc[p].lo);
            acc[p].hi = fma(w_scale * sa1.x, fma(zp4, sa1.y, float4(prod[p].hi)), acc[p].hi);
          }
        }
      }
    };

    run_row_tile(0u, sums0);
    run_row_tile(1u, sums1);
  }

  UZU_UNROLL(full)
  for (uint p = 0; p < PANELS; ++p) {
    UZU_UNROLL(full)
    for (uint h = 0; h < 2; ++h) {
      uint i = token_row(p, h);
      if (i < w.chunk_m)
        store(i, cell.y * 4, h ? sums0[p].hi : sums0[p].lo, h ? sums1[p].hi : sums1[p].lo);
    }
  }
}

template <bool MXU, typename StageT, typename InputRow>
METAL_FUNC void project_mirai_s_to_tgm(
    uint batch_dim,
    WorkChunk w,
    const device uint* routes,
    TailBitingSlice mat,
    const device uint4* input,
    const device float2* input_scales,
    uint row0,
    uint lane,
    InputRow input_row,
    threadgroup StageT* dst,
    uint row_stride,
    uint col_base
) {
  if constexpr (MXU) {
    const bool cache_l2 = !w.grouped && batch_dim > 32u;
    auto store = [&](uint i, uint col, float4 v) {
      *reinterpret_cast<threadgroup vec<StageT, 4>*>(dst + i * row_stride + col_base + col) = vec<StageT, 4>(v);
    };
    if (w.chunk_m > 16u)
      project_mirai_s_nax_int8<2, false>(routes, w, mat, input, input_scales, row0, cache_l2, lane, input_row, store);
    else
      project_mirai_s_nax_int8<1, false>(routes, w, mat, input, input_scales, row0, cache_l2, lane, input_row, store);
  } else {
    auto emit = [&](uint t, uint col, float v) { dst[t * row_stride + col_base + col] = StageT(v); };
    if (w.chunk_m <= 8u)
      project_mirai_s_simd<2u, 1u>(routes, w, mat, input, row0, 0u, w.chunk_m, lane, input_row, emit);
    else
      project_mirai_s_simd<2u, 2u>(routes, w, mat, input, row0, 0u, w.chunk_m, lane, input_row, emit);
  }
}

// Non-persistent dynamic work-stealing GateUp: fixed `workers` TGs keep stack/TLB footprint tiny
// and balance skewed routed chunks (<= 32 tokens each) across all cores with zero grid barriers.
template <uzu::matmul::MetalMatmul MATMUL>
VARIANTS(MATMUL, MetalMatmul::SimdMat8x8x8, MetalMatmul::Mxu16x16x16, MetalMatmul::Mxu8x16x16)
KERNEL(MoeGateUp)(
    const device uint4* input,
    const constant uzu::moe::MoeWeights& weights,
    const device MoeTailBitingExpert* tb_experts OPTIONAL(format == MoeExpertFormat::MiraiS),
    const device uint* routes,
    const device uint* chunks_raw OPTIONAL(grouped),
    device atomic_uint* sync_raw,
    const device float2* input_scales OPTIONAL(int8_mxu),
    device bfloat* hidden,
    device float2* hidden_scales OPTIONAL(int8_mxu),
    const uint model_dim SPECIALIZE,
    const uint hidden_dim SPECIALIZE,
    const uint num_shared SPECIALIZE,
    const uint num_active SPECIALIZE,
    const uzu::moe::MoeExpertFormat format SPECIALIZE,
    const bool int8_mxu SPECIALIZE,
    const bool grouped SPECIALIZE,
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
    const uint workers AUTOSPECIALIZE(MATMUL.staged_gate_up_workers(grouped, int8_mxu, context.gpu_core_count)),
    const constant uint& batch_dim,
    threadgroup float* projection THREADGROUP(MATMUL.staged_gate_up_tgm_floats(format, grouped, int8_mxu)),
    uint worker GROUPS(workers),
    uint lane THREADS(METAL_SIMD_SIZE),
    uint sg THREADS(4)
) {
  constexpr bool MXU = staged_is_mxu(MATMUL);
  constexpr uint CHUNK = MXU ? 32u : 16u;
  const uint blocks =
      format == MoeExpertFormat::MiraiS ? (hidden_dim / 128u) : (int8_mxu ? (hidden_dim / 64u) : (hidden_dim / 32u));
  auto& sync = *reinterpret_cast<device StagedSync*>(sync_raw);
  const device StagedChunk* chunks = reinterpret_cast<const device StagedChunk*>(chunks_raw);
  uint total_chunks =
      grouped
          ? (num_shared * div_ceil(batch_dim, CHUNK) + atomic_load_explicit(&sync.chunk_count, memory_order_relaxed))
          : (batch_dim * num_active);
  uint end = total_chunks * blocks;
  if (end == 0)
    return;
  uint step = end >= workers * 32u ? min(blocks, 4u) : 1u;

  ExpertActivation activation{
      act_type,
      alpha,
      gate_min,
      gate_max,
      up_min,
      up_max,
      has_gate_soft_cap,
      gate_soft_cap,
      has_up_soft_cap,
      up_soft_cap
  };

  for_each_work(
      0u,
      end,
      workers,
      worker,
      step,
      [&] {
        return steal_threadgroup_work(
            &sync.gate_up_queue,
            reinterpret_cast<threadgroup uint*>(projection),
            step,
            sg,
            lane
        );
      },
      [&](uint b, bool first) {
        if (!first)
          threadgroup_barrier(mem_flags::mem_threadgroup);
        WorkChunk w = decode_staged_chunk(b, blocks, routes, chunks, num_shared, num_active, batch_dim, CHUNK, grouped);
        uint block = w.block_idx;

        if (format == MoeExpertFormat::MiraiS) {
          TailBitingSlice mat =
              tail_biting_projection<true>(weights, tb_experts, w.expert, num_shared, model_dim, 2u * hidden_dim);
          uint up_row0 = block * 128u + sg * 32u;
          threadgroup bfloat* proj_bf16 = reinterpret_cast<threadgroup bfloat*>(projection);
          UZU_UNROLL(1)
          for (uint part = 0; part < 2u; ++part) {
            project_mirai_s_to_tgm<MXU>(
                batch_dim,
                w,
                routes,
                mat,
                input,
                input_scales,
                part * hidden_dim + up_row0,
                lane,
                [](uint2 p) { return p.x; },
                proj_bf16,
                256u,
                part * 128u + sg * 32u
            );
          }
        } else {
          ExpertSlice mat = expert_projection<true>(weights, w.expert, num_shared, model_dim, 2 * hidden_dim, format);
          if constexpr (MXU) {
            if (int8_mxu) {
              uint sg_row0 = (sg & 1u) * hidden_dim + block * 64u + (sg >> 1u) * 32u;
              constexpr bool FUSED_FP = MATMUL == MetalMatmul::Mxu8x16x16;
              auto store = [&](uint i, uint col, float4 v0, float4 v1) {
                *reinterpret_cast<threadgroup float4*>(projection + i * 128u + sg * 32u + col) = v0;
                *reinterpret_cast<threadgroup float4*>(projection + i * 128u + sg * 32u + 16u + col) = v1;
              };
              if (w.chunk_m > 16u) {
                project_nax_int8_32x32_l1<2, FUSED_FP>(
                    batch_dim,
                    w,
                    routes,
                    mat,
                    input,
                    input_scales,
                    sg_row0,
                    lane,
                    [](uint2 p) { return p.x; },
                    store
                );
              } else {
                project_nax_int8_32x32_l1<1, FUSED_FP>(
                    batch_dim,
                    w,
                    routes,
                    mat,
                    input,
                    input_scales,
                    sg_row0,
                    lane,
                    [](uint2 p) { return p.x; },
                    store
                );
              }
            } else {
              uint row = (sg / 2u) * hidden_dim + block * 32u + (sg % 2u) * 16u;
              auto store = [&](uint i, uint col, float4 vals) {
                *reinterpret_cast<threadgroup float4*>(projection + i * 64u + sg * 16u + col) = vals;
              };
              if (w.chunk_m > 16u)
                project_nax<2>(routes, w, mat, input, row, lane, [](uint2 p) { return p.x; }, store);
              else
                project_nax<1>(routes, w, mat, input, row, lane, [](uint2 p) { return p.x; }, store);
            }
          } else {
            uint row = (sg / 2u) * hidden_dim + block * 32u + (sg % 2u) * 16u;
            auto store = [&](uint t, uint col, float v) { projection[t * 64u + sg * 16u + col] = v; };
            project_panel(w, routes, mat, input, row, lane, [](uint2 p) { return p.x; }, store);
          }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        device int8_t* hidden_i8 = reinterpret_cast<device int8_t*>(hidden);
        for (uint t = sg; t < w.chunk_m; t += 4u) {
          uint2 pair = w.token_slot(routes, t);
          size_t h_row = size_t(pair.x) * num_active + pair.y;
          if (format == MoeExpertFormat::MiraiS) {
            uint col = block * 128u + lane * 4u;
            threadgroup bfloat* row_tgm = reinterpret_cast<threadgroup bfloat*>(projection) + t * 256u;
            float4 u = float4(*reinterpret_cast<threadgroup bfloat4*>(row_tgm + lane * 4u));
            float4 g = float4(*reinterpret_cast<threadgroup bfloat4*>(row_tgm + 128u + lane * 4u));
            float4 h = activate_hidden_mirai_s_f32(u, g, activation, weights, w.expert, hidden_dim, col, lane);
            if (int8_mxu) {
              const auto qg = quantize_simd_group<4u>(h);
              *reinterpret_cast<device vec<int8_t, 4>*>(hidden_i8 + h_row * hidden_dim + col) = qg.q;
              if (lane == 0u)
                hidden_scales[h_row * blocks + block] = qg.scale;
            } else {
              *reinterpret_cast<device bfloat4*>(hidden + h_row * hidden_dim + col) = bfloat4(h);
            }
          } else if (MXU && int8_mxu) {
            uint h_block = block * 64u;
            threadgroup float* row_tgm = projection + t * 128u + lane;
            float h0 = activate_hidden_f32(
                row_tgm[0],
                row_tgm[32],
                activation,
                MoeExpertFormat::MiraiM,
                weights,
                hidden_dim,
                h_block + lane,
                lane
            );
            float h1 = activate_hidden_f32(
                row_tgm[64],
                row_tgm[96],
                activation,
                MoeExpertFormat::MiraiM,
                weights,
                hidden_dim,
                h_block + 32u + lane,
                lane
            );
            const auto qg = quantize_simd_group<2u>(float2(h0, h1));
            const uint dst_cy = (lane >> 3u) * 16u + (lane & 7u);
            device int8_t* dst = hidden_i8 + h_row * hidden_dim + h_block;
            dst[dst_cy] = qg.q.x;
            dst[dst_cy + 8u] = qg.q.y;
            if (lane == 0u)
              hidden_scales[h_row * blocks + block] = qg.scale;
          } else {
            uint col = block * 32u + lane;
            auto proj = projection + t * 64u + lane;
            hidden[h_row * hidden_dim + col] =
                activate_hidden(proj[0], proj[32], activation, format, weights, hidden_dim, col, lane);
          }
        }
      }
  );
}

// Non-persistent dynamic work-stealing Down: SIMDgroup-stealing (0 TGM) for MiraiM/Nvfp4,
// threadgroup-stealing (128-col H128 + per-expert signs in TGM) for MiraiS.
template <uzu::matmul::MetalMatmul MATMUL>
VARIANTS(MATMUL, MetalMatmul::SimdMat8x8x8, MetalMatmul::Mxu16x16x16, MetalMatmul::Mxu8x16x16)
KERNEL(MoeDown)(
    const device uint4* hidden,
    const constant uzu::moe::MoeWeights& weights,
    const device MoeTailBitingExpert* tb_experts OPTIONAL(format == MoeExpertFormat::MiraiS),
    const device uint* routes,
    const device uint* chunks_raw OPTIONAL(grouped),
    device atomic_uint* sync_raw,
    const device float* expert_scores,
    const device float2* hidden_scales OPTIONAL(int8_mxu),
    device atomic_float* accum,
    const uint model_dim SPECIALIZE,
    const uint hidden_dim SPECIALIZE,
    const uint num_shared SPECIALIZE,
    const uint num_active SPECIALIZE,
    const uzu::moe::MoeExpertFormat format SPECIALIZE,
    const bool int8_mxu SPECIALIZE,
    const bool grouped SPECIALIZE,
    const uint workers AUTOSPECIALIZE(MATMUL.staged_down_workers(format, grouped, context.gpu_core_count)),
    const constant uint& batch_dim,
    threadgroup float* projection THREADGROUP(MATMUL.staged_down_tgm_floats(format, grouped)),
    uint worker GROUPS(workers),
    uint lane THREADS(METAL_SIMD_SIZE),
    uint sg THREADS(4)
) {
  constexpr bool MXU = staged_is_mxu(MATMUL);
  constexpr uint CHUNK = MXU ? 32u : 16u;
  auto& sync = *reinterpret_cast<device StagedSync*>(sync_raw);
  const device StagedChunk* chunks = reinterpret_cast<const device StagedChunk*>(chunks_raw);
  uint total_chunks =
      grouped
          ? (num_shared * div_ceil(batch_dim, CHUNK) + atomic_load_explicit(&sync.chunk_count, memory_order_relaxed))
          : (batch_dim * num_active);
  const bool tg_work = format == MoeExpertFormat::MiraiS;
  const uint block_rows = tg_work ? 128u : (int8_mxu ? 32u : 16u);
  const uint n_blocks = div_ceil(model_dim, block_rows);
  const uint end = total_chunks * n_blocks;
  if (end == 0)
    return;
  const uint work_units = tg_work ? workers : workers * 4u;
  const uint work_id = tg_work ? worker : worker * 4u + sg;
  const uint step =
      tg_work ? (end >= workers * 32u ? min(n_blocks, 4u) : 1u) : clamp(end / (work_units * 8u), 1u, min(n_blocks, 4u));
  auto hidden_row = [&](uint2 p) { return p.x * num_active + p.y; };

  for_each_work(
      0u,
      end,
      work_units,
      work_id,
      step,
      [&] {
        return tg_work ? steal_threadgroup_work(
                             &sync.down_queue,
                             reinterpret_cast<threadgroup uint*>(projection),
                             step,
                             sg,
                             lane
                         )
                       : steal_simd_work(&sync.down_queue, step, lane);
      },
      [&](uint b, bool first) {
        if (tg_work && !first)
          threadgroup_barrier(mem_flags::mem_threadgroup);
        WorkChunk w =
            decode_staged_chunk(b, n_blocks, routes, chunks, num_shared, num_active, batch_dim, CHUNK, grouped);
        uint row = w.block_idx * block_rows;

        if (format == MoeExpertFormat::MiraiS) {
          TailBitingSlice mat =
              tail_biting_projection<false>(weights, tb_experts, w.expert, num_shared, hidden_dim, model_dim);
          project_mirai_s_to_tgm<MXU>(
              batch_dim,
              w,
              routes,
              mat,
              hidden,
              hidden_scales,
              row + sg * 32u,
              lane,
              hidden_row,
              projection,
              128u,
              sg * 32u
          );
          threadgroup_barrier(mem_flags::mem_threadgroup);
          const device uint* down_out_signs = weights.down_output_signs + size_t(w.expert) * (model_dim / 32u);
          for (uint t = sg; t < w.chunk_m; t += 4u) {
            uint2 pair = w.token_slot(routes, t);
            uint col = row + lane * 4u;
            float4 v = *reinterpret_cast<threadgroup float4*>(projection + t * 128u + lane * 4u);
            v = hadamard::simdgroup_transform_vector(ushort(lane), v, 128u);
            v = hadamard::apply_signs(v, down_out_signs, col);
            uint h_row = hidden_row(pair);
            store_accum<4u>(accum, grouped, pair, h_row, model_dim, col, v * expert_scores[h_row]);
          }
        } else {
          ExpertSlice mat = expert_projection<false>(weights, w.expert, num_shared, hidden_dim, model_dim, format);
          if constexpr (MXU) {
            if (int8_mxu) {
              constexpr bool FUSED_FP = MATMUL == MetalMatmul::Mxu8x16x16;
              auto store = [&](uint i, uint col, float4 v0, float4 v1) {
                uint2 p = w.token_slot(routes, i);
                uint h_row = hidden_row(p);
                float sc = expert_scores[h_row];
                store_accum<4u>(accum, grouped, p, h_row, model_dim, row + col, v0 * sc);
                store_accum<4u>(accum, grouped, p, h_row, model_dim, row + 16u + col, v1 * sc);
              };
              if (w.chunk_m > 16u) {
                project_nax_int8_32x32_l1<2, FUSED_FP>(
                    batch_dim,
                    w,
                    routes,
                    mat,
                    hidden,
                    hidden_scales,
                    row,
                    lane,
                    hidden_row,
                    store
                );
              } else {
                project_nax_int8_32x32_l1<1, FUSED_FP>(
                    batch_dim,
                    w,
                    routes,
                    mat,
                    hidden,
                    hidden_scales,
                    row,
                    lane,
                    hidden_row,
                    store
                );
              }
            } else {
              auto store = [&](uint i, uint col, float4 vals) {
                uint2 p = w.token_slot(routes, i);
                uint h_row = hidden_row(p);
                store_accum<4u>(accum, grouped, p, h_row, model_dim, row + col, vals * expert_scores[h_row]);
              };
              if (w.chunk_m > 16u)
                project_nax<2>(routes, w, mat, hidden, row, lane, hidden_row, store);
              else
                project_nax<1>(routes, w, mat, hidden, row, lane, hidden_row, store);
            }
          } else {
            auto store = [&](uint t, uint col, float v) {
              uint2 p = w.token_slot(routes, t);
              uint h_row = hidden_row(p);
              store_accum<1u>(accum, grouped, p, h_row, model_dim, row + col, v * expert_scores[h_row]);
            };
            project_panel(w, routes, mat, hidden, row, lane, hidden_row, store);
          }
        }
      }
  );
}

KERNEL(MoeOutput)(
    const device float* accum,
    const constant uzu::moe::MoeWeights& weights,
    device bfloat* output,
    const uint model_dim SPECIALIZE,
    const uzu::moe::MoeExpertFormat format SPECIALIZE,
    const constant uint& batch_dim,
    const constant uint& rows_per_token,
    uint col AXIS(model_dim, 256),
    uint token AXIS(batch_dim, 1)
) {
  uint i = token * model_dim + col;
  float sum = 0;
  for (uint r = 0; r < rows_per_token; ++r)
    sum += accum[(size_t(token) * rows_per_token + r) * model_dim + col];
  output[i] = down_output(sum, format, weights.down_output_signs, col, col % 32);
}
