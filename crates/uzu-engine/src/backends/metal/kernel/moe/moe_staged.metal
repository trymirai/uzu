#include "moe_tree.h"
#include "../common/packed_simd8.h"

// Byte offset within a 64-byte group storing {slice0[cy], slice1[cy]} as four uint4 packets for 128-bit loads.
METAL_FUNC uint interleave_u4_offset(uint c) { return ((c >> 3u) & 3u) * 16u + (c >> 5u) * 8u + (c & 7u); }

METAL_FUNC float4 unpack_zp4(ushort zp2) {
  return float4(float(zp2 & 15u), float((zp2 >> 4u) & 15u), float((zp2 >> 8u) & 15u), float(zp2 >> 12u));
}

// Prepare GateUp inputs. Packed SIMD8 uses FP16, MXU uses grouped INT8,
// and MiraiS applies the input rotation before storing INT8 or BF16.
KERNEL(MoePrepareInput)(
    const device bfloat* input,
    const device uint* up_input_signs OPTIONAL(format == MoeExpertFormat::MiraiS),
    device uchar* prepared_input,
    device float2* input_scales OPTIONAL(int8_mxu),
    const uint model_dim SPECIALIZE,
    const uzu::moe::MoeExpertFormat format SPECIALIZE,
    const bool int8_mxu SPECIALIZE,
    const constant uint& batch_dim,
    uint lane THREADS(METAL_SIMD_SIZE),
    uint sg THREADS(4),
    uint tg GROUPS(if format == MoeExpertFormat::MiraiS {
      (batch_dim * (model_dim / 128)).div_ceil(4)
    } else {(batch_dim * (model_dim / 64)).div_ceil(4)})
) {
  const uint group = tg * 4 + sg;
  if (format == MoeExpertFormat::MiraiS) {
    if (group < batch_dim * (model_dim / 128))
      prepare_mirai_s_group(
          reinterpret_cast<const device bfloat4*>(input),
          up_input_signs,
          prepared_input,
          input_scales,
          model_dim,
          group,
          lane,
          int8_mxu
      );
    return;
  }
  if (group >= batch_dim * (model_dim / 64))
    return;
  const uint i = group * METAL_SIMD_SIZE + lane;
  const bfloat2 x = reinterpret_cast<const device bfloat2*>(input)[i];
  if (int8_mxu) {
    const auto q = quantize_simd_group<2>(float2(x));
    const uint offset = group * 64 + interleave_u4_offset(lane * 2);
    *reinterpret_cast<device vec<int8_t, 2>*>(prepared_input + offset) = q.q;
    if (lane == 0)
      input_scales[group] = q.scale;
  } else {
    reinterpret_cast<device half2*>(prepared_input)[i] = half2(x);
  }
}

template <uzu::matmul::MetalMatmul MATMUL, uint SPLITS>
VARIANTS(MATMUL, MetalMatmul::SimdMat8x8x8, MetalMatmul::Mxu16x16x16, MetalMatmul::Mxu8x16x16)
VARIANTS(SPLITS, 1, 16)
CONSTRAINT(SPLITS == 1 || MATMUL == MetalMatmul::SimdMat8x8x8)
KERNEL(MoeRouterLogits)(
    const device uint4* input,
    const device uint4* router_weights,
    const device bfloat* router_bias OPTIONAL(has_router_bias),
    device float* logits,
    const uint model_dim SPECIALIZE,
    const uint num_routed SPECIALIZE,
    const bool has_router_bias SPECIALIZE,
    const constant uint& batch_dim,
    threadgroup float* partials THREADGROUP(if SPLITS == 1 { 1 } else { SPLITS * 128 }),
    uint lane THREADS(METAL_SIMD_SIZE),
    uint split THREADS(SPLITS),
    uint expert_tile GROUPS(num_routed.div_ceil(if MATMUL.is_mxu() { 16 } else { 8 })),
    uint token_tile GROUPS(batch_dim.div_ceil(if MATMUL.is_mxu() && batch_dim > 128 { 32 } else { 16 }))
) {
  constexpr bool MXU = is_mxu(MATMUL);
  constexpr uint SIDE = MXU ? 16u : 8u;
  uint row = expert_tile * SIDE;
  uint tile_size = MXU && batch_dim <= 128 ? SIDE : 2 * SIDE;
  uint token = token_tile * tile_size;
  RouterTile<SIDE> tile{model_dim, num_routed, row, token, min(tile_size, batch_dim - token)};
  tile.project(input, router_weights, split, SPLITS, lane);

  if constexpr (SPLITS > 1) {
    auto parts = reinterpret_cast<threadgroup float2*>(partials);
    // Write both panels so the compiler keeps the sums in registers.
    // Only live panels participate in the reduction below.
    for (uint p = 0; p < 2; ++p)
      parts[(p * SPLITS + split) * 32 + lane] = tile.sums[p];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Each remaining SIMD group reduces and stores one token panel.
    if (split >= tile.panels())
      return;
    tile.token += split * SIDE;
    tile.live = min(SIDE, tile.live - split * SIDE);
    tile.sums[0] = 0;
    UZU_UNROLL(full)
    for (uint s = 0; s < SPLITS; ++s)
      tile.sums[0] += parts[(split * SPLITS + s) * 32 + lane];
  }
  tile.store(logits, has_router_bias ? router_bias : nullptr, lane);
}

KERNEL(MoeSelectExperts)(
    const device uint4* input,
    const device bfloat* gate_weights OPTIONAL(has_shared_gate),
    const device float* expert_bias
        OPTIONAL(routing_mode != MoeRoutingMode::Softmax && routing_mode != MoeRoutingMode::Sigmoid),
    device float* logits,
    device uint* expert_ids,
    device float* expert_scores,
    device uint* routes OPTIONAL(chunk_size > 1),
    device atomic_uint* counts OPTIONAL(chunk_size > 1),
    device atomic_uint* chunks OPTIONAL(chunk_size > 1),
    const uint model_dim SPECIALIZE,
    const uint num_shared SPECIALIZE,
    const uint num_routed SPECIALIZE,
    const uint num_routed_active SPECIALIZE,
    const bool has_shared_gate SPECIALIZE,
    const uzu::moe::MoeRoutingMode routing_mode SPECIALIZE,
    const float weight_scale SPECIALIZE,
    const uint chunk_size SPECIALIZE,
    const constant uint& batch_dim,
    uint lane THREADS(METAL_SIMD_SIZE),
    uint sg THREADS(4),
    uint token_group GROUPS(if has_shared_gate { batch_dim.div_ceil(2) } else {batch_dim.div_ceil(4)})
) {
  // For gated experts, SIMD groups 0 and 1 select routed slots while 2
  // and 3 compute the independent shared scores for those same tokens.
  uint token = has_shared_gate ? token_group * 2u + (sg & 1u) : token_group * 4u + sg;
  if (token >= batch_dim)
    return;
  uint base = token * (num_shared + num_routed_active);
  ExpertSlots slots{expert_ids + base, expert_scores + base, num_shared};
  const bool gate_group = has_shared_gate && sg >= 2;
  if (num_shared > 0 && (!has_shared_gate || gate_group))
    slots.route_shared(input + size_t(token) * (model_dim / 8), gate_weights, model_dim, has_shared_gate, lane);
  if (gate_group)
    return;
  MoeRouter router{num_routed, num_routed_active, routing_mode, weight_scale, expert_bias};
  RoutedPairs pairs{routes, counts, batch_dim, num_routed, batch_dim <= chunk_size ? chunks : nullptr};
  router.select({logits + size_t(token) * num_routed}, slots, lane, [&](uint slot, uint expert) {
    if (chunk_size > 1)
      pairs.append(token, slot, expert);
  });
}

KERNEL(MoeSelectTreeSet)(
    const device uint4* input,
    const device bfloat* gate_weights OPTIONAL(has_shared_gate),
    const device float* logits,
    const device uzu::trie::TrieNode* trie,
    device float* tree_scratch,
    device uint* expert_ids,
    device float* expert_scores,
    device uint* routes,
    device atomic_uint* counts,
    device atomic_uint* chunks,
    const uint model_dim SPECIALIZE,
    const uint num_shared SPECIALIZE,
    const uint num_routed SPECIALIZE,
    const uint num_routed_active SPECIALIZE,
    const bool has_shared_gate SPECIALIZE,
    const float weight_scale SPECIALIZE,
    const float mass_floor SPECIALIZE,
    const uint chunk_size SPECIALIZE,
    const constant uint& batch_dim,
    threadgroup TreeSet& st,
    uint lane THREADS(METAL_SIMD_SIZE),
    uint sg THREADS(4),
    uint group GROUPS(1)
) {
  (void)group;
  const uint tid = sg * 32 + lane;
  const uint k = min(num_routed_active, num_routed);
  const uint active = num_shared + num_routed_active;
  auto slots = [&](uint n) { return ExpertSlots{expert_ids + n * active, expert_scores + n * active, num_shared}; };
  device float* values = tree_scratch;
  device float* weights_per_node = values + size_t(batch_dim) * num_routed;
  device float* retained = weights_per_node + batch_dim;
  device float* inverse = retained + batch_dim;
  device float* best = inverse + batch_dim;

  float weight = 0;
  for (uint n = tid; n < batch_dim; n += 128) {
    float w = node_weight(trie[n]);
    weights_per_node[n] = w;
    weight += w;
    retained[n] = 0;
    inverse[n] = 1.0f / TREE_KAPPA;
    for (uint i = 0; i < k; ++i)
      best[n * k + i] = 0;
  }
  float subtotal = simd_sum(weight);
  if (lane == 0)
    st.gains[sg] = subtotal;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = st.total_gain();
  if (total <= 0) {
    for (uint n = tid; n < batch_dim; n += 128)
      weights_per_node[n] = 1;
    total = float(batch_dim);
  }

  for (uint n = sg; n < batch_dim; n += 4) {
    if (num_shared > 0)
      slots(n).route_shared(input + size_t(n) * (model_dim / 8), gate_weights, model_dim, has_shared_gate, lane);
    auto row = logits + n * num_routed;
    auto norm = tree_mass(row, num_routed, k, lane);
    for (uint e = lane; e < num_routed; e += 32)
      values[n * num_routed + e] = norm.value(row[e]);
  }
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

  auto score = [&](uint, uint e) {
    float utility = 0;
    for (uint n = 0; n < batch_dim; ++n) {
      float gain = values[n * num_routed + e] - best[n * k];
      if (gain > 0)
        utility = fma(weights_per_node[n], log2(fma(gain, inverse[n], 1.0f)), utility);
    }
    return utility;
  };
  auto add = [&](uint e) {
    float weighted_gain = 0;
    for (uint n = tid; n < batch_dim; n += 128) {
      float gain = keep_top_k(best + n * k, k, values[n * num_routed + e]);
      if (gain > 0) {
        retained[n] += gain;
        inverse[n] = 1.0f / max(retained[n], TREE_KAPPA);
        weighted_gain = fma(weights_per_node[n], gain, weighted_gain);
      }
    }
    return weighted_gain;
  };
  const uint size = st.grow<true>(num_routed, k, mass_floor * total, sg, lane, score, add);

  RoutedPairs pairs{routes, counts, batch_dim, num_routed, batch_dim <= chunk_size ? chunks : nullptr};
  for (uint n = sg; n < batch_dim; n += 4) {
    st.route(
        logits + n * num_routed,
        slots(n),
        num_routed,
        num_routed_active,
        size,
        weight_scale,
        lane,
        [&](uint slot, uint e) { pairs.append(n, slot, e); }
    );
  }
}

// An expert can span multiple chunks in prefill. Put them next to each
// other so consecutive tiles can reuse the same weights.
KERNEL(MoeGroupExperts)(
    device uint* routes,
    const device uint* counts,
    device atomic_uint* chunk_count,
    const uint num_routed SPECIALIZE,
    const uint chunk_size SPECIALIZE,
    const constant uint& batch_dim,
    uint expert AXIS(num_routed, 128)
) {
  uint rows = counts[expert];
  if (!rows)
    return;
  uint chunks = div_ceil(rows, chunk_size);
  uint base = atomic_fetch_add_explicit(chunk_count, chunks, memory_order_relaxed);
  for (uint i = 0; i < chunks; ++i)
    routes[batch_dim * num_routed + base + i] = i * chunk_size * num_routed + expert;
}

// Direct work uses the selected IDs. Grouped work starts with shared
// experts, then the routed chunks, each encoded as (first row, expert).
struct StagedRoutes {
  const device uint *pairs, *counts;
  uint num_shared, num_routed, num_active, batch, chunk_size;

  METAL_FUNC WorkChunk decode(uint index, uint block) const {
    if (chunk_size == 1)
      return {pairs[index], block, ((index / num_active) << 8) | (index % num_active), 1};

    uint per_expert = div_ceil(batch, chunk_size);
    if (index < num_shared * per_expert) {
      uint expert = index / per_expert;
      uint token = (index % per_expert) * chunk_size;
      return {expert, block, (token << 8) | expert, min(chunk_size, batch - token)};
    }
    uint entry = pairs[batch * num_routed + index];
    uint expert = entry % num_routed;
    uint first = entry / num_routed;
    uint rows = min(chunk_size, counts[expert] - first);
    return {num_shared + expert, block, expert * batch + first, rows, pairs, first == 0};
  }
};

// For sparsely selected experts, use the same packed matrix as the 8x8
// projection but let eight lanes cooperate on K for each pair of outputs.
template <uint ROWS, typename InputRow, typename Store>
METAL_FUNC void project_sparse(
    WorkChunk w,
    ExpertSlice mat,
    const device uint4* input,
    uint row,
    uint lane,
    InputRow input_row,
    Store store
) {
  const ushort2 cell = lane_cell(lane);
  uint2 pairs[ROWS];
  const device uint4* x[ROWS];
  UZU_UNROLL(full)
  for (uint t = 0; t < ROWS; ++t) {
    pairs[t] = w.token_slot(t);
    x[t] = input + size_t(input_row(pairs[t])) * mat.row_u32_stride + cell.x;
  }
  float2 sums[ROWS] = {};
  auto codes = reinterpret_cast<const device uint2*>(mat.w) + row / 8 * mat.groups * 32 + lane;
  // Keep one G64 group live at a time to limit register pressure on M1 Max.
  UZU_UNROLL(1)
  for (uint g = 0; g < mat.groups; ++g) {
    const uint2 packet = codes[g * 32];
    const uint index = g * mat.out_dim + row + 2 * cell.y;
    const float2 scale = float2(*reinterpret_cast<const device bfloat2*>(mat.affine_scales() + index));
    const half2 origin = uzu::packed_simd8::origin4(mat.zp[index / 2]);
    UZU_UNROLL(full)
    for (uint t = 0; t < ROWS; ++t) {
      const uint4 a = x[t][g * 8];
      float2 prod = 0;
      UZU_UNROLL(full)
      for (uint i = 0; i < 8; ++i) {
        const half2 weights = uzu::packed_simd8::unpack4(packet, i, origin);
        prod = fma(float(as_type<half2>(a[i / 2])[i % 2]), float2(weights), prod);
      }
      sums[t] = fma(scale, prod, sums[t]);
    }
  }
  UZU_UNROLL(full)
  for (uint t = 0; t < ROWS; ++t) {
    float2 v = sums[t];
    v += simd_shuffle_xor(v, 2);
    v += simd_shuffle_xor(v, 4);
    v += simd_shuffle_xor(v, 16);
    if (cell.x == 0)
      store(t, pairs[t], cell.y * 2, v);
  }
}

template <typename InputRow, typename Store>
METAL_FUNC void project_panel(
    WorkChunk w,
    ExpertSlice mat,
    const device uint4* input,
    uint row,
    uint lane,
    bool packed_simd8,
    InputRow input_row,
    Store store
) {
  if (packed_simd8) {
    if (w.sparse()) {
      if (w.chunk_m == 1)
        return project_sparse<1>(w, mat, input, row, lane, input_row, store);
      return project_sparse<2>(w, mat, input, row, lane, input_row, store);
    }
    const ushort2 cell = lane_cell(lane);
    const uint2 pair = w.token_slot(min(uint(cell.x), w.chunk_m - 1));
    const float2 sum = uzu::packed_simd8::project<4>(
        input + size_t(input_row(pair)) * mat.row_u32_stride,
        mat.w,
        mat.affine_scales(),
        mat.zp,
        row,
        mat.in_dim,
        mat.out_dim,
        0,
        mat.groups,
        lane
    );
    if (cell.x < w.chunk_m)
      store(cell.x, pair, cell.y * 2, sum);
    return;
  }
  project_simd8<CachePolicy::Cached>(w, mat, input, row, 0u, w.chunk_m, lane, input_row, store);
}

// One G64 covers four integer multiplies. Unpack weights as unsigned
// nibbles, then apply zero point and both scales in FP32.
template <uint PANELS, bool FUSED_FP, typename InputRow, typename Store>
METAL_FUNC void project_nax_int8(
    WorkChunk w,
    ExpertSlice mat,
    const device uint4* q_input_u4,
    const device float2* q_scales,
    uint row0,
    uint lane,
    InputRow input_row,
    Store store
) {
  ushort2 cell = lane_cell(lane);
  const uint groups = mat.in_dim / 64;
  MxuRows<PANELS> rows{cell};
  rows.load(w, groups * 4, 2, input_row);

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
    uint g4 = g * 4u + cell.y;
    UZU_UNROLL(full)
    for (uint p = 0; p < PANELS; ++p) {
      a0[p] = q_input_u4[rows.base[p][0] + g4];
      a1[p] = q_input_u4[rows.base[p][1] + g4];
    }

    auto run_row_tile = [&](uint r, thread Tile<16>(&acc)[PANELS]) {
      const device uint* r_tile = tile_ptr + r * 128u;
      uint4 words = load_cache_control<CachePolicy::BypassL1>(reinterpret_cast<const device uint4*>(r_tile) + lane);
      float4 zp4 = unpack_zp4(*reinterpret_cast<const device ushort*>(zp_ptr + r * 8u));
      const float4 w_scale = float4(*reinterpret_cast<const device bfloat4*>(sc_ptr + r * 16u));
      I32x8 prod[PANELS] = {};
      UZU_UNROLL(full)
      for (uint k = 0; k < 4; ++k) {
        const uint2 packed = k < 2 ? words.xy : words.zw;
        const uint2 b = (packed >> ((k % 2) * 4)) & 0x0f0f0f0fu;
        UZU_UNROLL(full)
        for (uint p = 0; p < PANELS; ++p) {
          const uint2 a(a0[p][k], a1[p][k]);
          if (k < 3) {
            prod[p] = igemm16x16x16<true, false>(a, b, prod[p]);
          } else {
            const auto fp = uzu::matmul::igemm_finish<FUSED_FP, false>(a, b, prod[p]);
            const float2 sa0 = q_scales[rows.base[p][0] / 4 + g];
            const float2 sa1 = q_scales[rows.base[p][1] / 4 + g];
            acc[p].lo = fma(w_scale * sa0.x, fma(zp4, sa0.y, fp.lo), acc[p].lo);
            acc[p].hi = fma(w_scale * sa1.x, fma(zp4, sa1.y, fp.hi), acc[p].hi);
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
      uint i = rows.token(p, h);
      if (i < w.chunk_m)
        store(i, cell.y * 4, h ? sums0[p].hi : sums0[p].lo, h ? sums1[p].hi : sums1[p].lo);
    }
  }
}

template <bool MXU, typename StageT, typename InputRow>
METAL_FUNC void project_mirai_s_to_tgm(
    WorkChunk w,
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
    constexpr auto L2 = CachePolicy::BypassL1;
    auto store = [&](uint i, uint col, float4 v) {
      *reinterpret_cast<threadgroup vec<StageT, 4>*>(dst + i * row_stride + col_base + col) = vec<StageT, 4>(v);
    };
    if (w.chunk_m > 16u)
      project_mirai_s_nax_int8<2, false, L2>(w, mat, input, input_scales, row0, lane, input_row, store);
    else
      project_mirai_s_nax_int8<1, false, L2>(w, mat, input, input_scales, row0, lane, input_row, store);
  } else {
    auto emit = [&](uint t, uint2, uint col, float v) { dst[t * row_stride + col_base + col] = StageT(v); };
    if (w.chunk_m <= 8u)
      project_mirai_s_simd<2u, 1u>(w, mat, input, row0, 0u, w.chunk_m, lane, input_row, emit);
    else
      project_mirai_s_simd<2u, 2u>(w, mat, input, row0, 0u, w.chunk_m, lane, input_row, emit);
  }
}

// A projection emits an output tile for each token/slot. The caller
// chooses which row feeds the multiply and where to put the tile.
template <MetalMatmul MATMUL, typename InputRow, typename Store>
METAL_FUNC void project_staged(
    WorkChunk w,
    ExpertSlice mat,
    const device uint4* input,
    const device float2* scales,
    uint row,
    uint lane,
    bool packed_simd8,
    bool int8_mxu,
    InputRow input_row,
    Store store
) {
  if constexpr (!is_mxu(MATMUL)) {
    project_panel(w, mat, input, row, lane, packed_simd8, input_row, store);
  } else if (int8_mxu) {
    constexpr bool FUSED = MATMUL == MetalMatmul::Mxu8x16x16;
    auto emit = [&](uint i, uint col, float4 lo, float4 hi) {
      uint2 pair = w.token_slot(i);
      store(i, pair, col, lo);
      store(i, pair, col + 16, hi);
    };
    if (w.chunk_m > 16)
      project_nax_int8<2, FUSED>(w, mat, input, scales, row, lane, input_row, emit);
    else
      project_nax_int8<1, FUSED>(w, mat, input, scales, row, lane, input_row, emit);
  } else {
    auto emit = [&](uint i, uint col, float4 v) { store(i, w.token_slot(i), col, v); };
    if (w.chunk_m > 16)
      project_nax<2>(w, mat, input, row, lane, input_row, emit);
    else
      project_nax<1>(w, mat, input, row, lane, input_row, emit);
  }
}

template <uzu::matmul::MetalMatmul MATMUL, uint SG>
VARIANTS(MATMUL, MetalMatmul::SimdMat8x8x8, MetalMatmul::Mxu16x16x16, MetalMatmul::Mxu8x16x16)
VARIANTS(SG, 4, 8)
CONSTRAINT(SG == 4 || MATMUL == MetalMatmul::SimdMat8x8x8)
KERNEL(MoeGateUp)(
    const device uint4* input,
    const constant uzu::moe::MoeWeights& weights,
    const device MoeTailBitingExpert* tb_experts OPTIONAL(format == MoeExpertFormat::MiraiS),
    const device uint* routes,
    const device uint* counts OPTIONAL(chunk_size > 1),
    const device float2* input_scales OPTIONAL(int8_mxu),
    device bfloat* hidden,
    device float2* hidden_scales OPTIONAL(int8_mxu),
    const uint model_dim SPECIALIZE,
    const uint hidden_dim SPECIALIZE,
    const uint num_shared SPECIALIZE,
    const uint num_routed SPECIALIZE,
    const uint num_active SPECIALIZE,
    const uzu::moe::MoeExpertFormat format SPECIALIZE,
    const bool int8_mxu SPECIALIZE,
    const uint chunk_size SPECIALIZE,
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
    const uint blocks SPECIALIZE,
    const constant uint& batch_dim,
    threadgroup float* projection THREADGROUP(chunk_size * if int8_mxu || format == MoeExpertFormat::MiraiS { 128 } else { 64 }),
    uint block GROUPS(INDIRECT),
    uint chunk GROUPS(INDIRECT),
    uint lane THREADS(METAL_SIMD_SIZE),
    uint sg THREADS(SG)
) {
  constexpr bool packed_simd8 = SG == 8;
  constexpr bool MXU = is_mxu(MATMUL);
  StagedRoutes work{routes, counts, num_shared, num_routed, num_active, batch_dim, chunk_size};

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

  WorkChunk w = work.decode(chunk, block);
  auto input_row = [](uint2 p) { return p.x; };

  if (format == MoeExpertFormat::MiraiS) {
    TailBitingSlice mat =
        tail_biting_projection<true>(weights, tb_experts, w.expert, num_shared, model_dim, 2u * hidden_dim);
    uint up_row0 = block * 128u + sg * 32u;
    threadgroup bfloat* proj_bf16 = reinterpret_cast<threadgroup bfloat*>(projection);
    UZU_UNROLL(1)
    for (uint part = 0; part < 2u; ++part) {
      project_mirai_s_to_tgm<MXU>(
          w,
          mat,
          input,
          input_scales,
          part * hidden_dim + up_row0,
          lane,
          input_row,
          proj_bf16,
          256u,
          part * 128u + sg * 32u
      );
    }
  } else {
    ExpertSlice mat = expert_projection<true>(weights, w.expert, num_shared, model_dim, 2 * hidden_dim, format);
    constexpr uint rows = 64 / SG;
    const uint row = int8_mxu ? (sg & 1u) * hidden_dim + block * 64u + (sg >> 1u) * 32u
                              : (sg / (SG / 2)) * hidden_dim + block * 32u + (sg % (SG / 2)) * rows;
    auto store = [&](uint t, uint2, uint col, auto v) {
      constexpr uint N = sizeof(v) / sizeof(float);
      auto dst = projection + (t * SG + sg) * (int8_mxu ? 32u : rows) + col;
      *reinterpret_cast<threadgroup vec<float, N>*>(dst) = v;
    };
    project_staged<MATMUL>(w, mat, input, input_scales, row, lane, packed_simd8, int8_mxu, input_row, store);
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);
  device int8_t* hidden_i8 = reinterpret_cast<device int8_t*>(hidden);
  for (uint t = sg; t < w.chunk_m; t += SG) {
    uint2 pair = w.token_slot(t);
    size_t h_row = size_t(pair.x) * num_active + pair.y;
    if (format == MoeExpertFormat::MiraiS) {
      uint col = block * 128u + lane * 4u;
      threadgroup bfloat* row_tgm = reinterpret_cast<threadgroup bfloat*>(projection) + t * 256u;
      float4 u = float4(*reinterpret_cast<threadgroup bfloat4*>(row_tgm + lane * 4u));
      float4 g = float4(*reinterpret_cast<threadgroup bfloat4*>(row_tgm + 128u + lane * 4u));
      float4 h = activate_hidden_mirai_s_f32(u, g, activation, weights, w.expert, hidden_dim, col, lane);
      store_mirai_s_group(h, hidden, hidden_scales, h_row * blocks + block, lane, int8_mxu);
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
      const uint dst_cy = interleave_u4_offset(lane);
      device int8_t* dst = hidden_i8 + h_row * hidden_dim + h_block;
      dst[dst_cy] = qg.q.x;
      dst[dst_cy + 8u] = qg.q.y;
      if (lane == 0u)
        hidden_scales[h_row * blocks + block] = qg.scale;
    } else {
      uint col = block * 32u + lane;
      auto proj = projection + t * 64u + lane;
      bfloat value = activate_hidden(proj[0], proj[32], activation, format, weights, hidden_dim, col, lane);
      if (packed_simd8)
        reinterpret_cast<device half*>(hidden)[h_row * hidden_dim + col] = half(value);
      else
        hidden[h_row * hidden_dim + col] = value;
    }
  }
}

// Four independent down tiles per threadgroup, or one shared 128-channel transform.
template <uzu::matmul::MetalMatmul MATMUL>
VARIANTS(MATMUL, MetalMatmul::SimdMat8x8x8, MetalMatmul::Mxu16x16x16, MetalMatmul::Mxu8x16x16)
KERNEL(MoeDown)(
    const device uint4* hidden,
    const constant uzu::moe::MoeWeights& weights,
    const device MoeTailBitingExpert* tb_experts OPTIONAL(format == MoeExpertFormat::MiraiS),
    const device uint* routes,
    const device uint* counts OPTIONAL(chunk_size > 1),
    const device float2* hidden_scales OPTIONAL(int8_mxu),
    device bfloat* contributions,
    const uint model_dim SPECIALIZE,
    const uint hidden_dim SPECIALIZE,
    const uint num_shared SPECIALIZE,
    const uint num_routed SPECIALIZE,
    const uint num_active SPECIALIZE,
    const uzu::moe::MoeExpertFormat format SPECIALIZE,
    const bool int8_mxu SPECIALIZE,
    const uint chunk_size SPECIALIZE,
    const bool packed_simd8 SPECIALIZE,
    const uint blocks SPECIALIZE,
    const constant uint& batch_dim,
    threadgroup float* projection THREADGROUP(if format == MoeExpertFormat::MiraiS { chunk_size * 128 } else { 1 }),
    uint chunk GROUPS(INDIRECT),
    uint unused GROUPS(INDIRECT),
    uint worker GROUPS(INDIRECT),
    uint lane THREADS(METAL_SIMD_SIZE),
    uint sg THREADS(4)
) {
  constexpr bool MXU = is_mxu(MATMUL);
  StagedRoutes work{routes, counts, num_shared, num_routed, num_active, batch_dim, chunk_size};
  (void)unused;
  const uint block = format == MoeExpertFormat::MiraiS ? worker : worker * 4 + sg;
  WorkChunk w = work.decode(chunk, block);
  auto hidden_row = [&](uint2 p) { return p.x * num_active + p.y; };
  uint row = w.block_idx * (model_dim / blocks);

  if (format == MoeExpertFormat::MiraiS) {
    TailBitingSlice mat =
        tail_biting_projection<false>(weights, tb_experts, w.expert, num_shared, hidden_dim, model_dim);
    project_mirai_s_to_tgm<
        MXU>(w, mat, hidden, hidden_scales, row + sg * 32u, lane, hidden_row, projection, 128u, sg * 32u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint t = sg; t < w.chunk_m; t += 4u) {
      uint2 pair = w.token_slot(t);
      uint col = row + lane * 4u;
      float4 v = mirai_s_down(projection + t * 128, weights.down_output_signs, w.expert, model_dim, col, lane);
      uint h_row = hidden_row(pair);
      store_bf16(contributions + size_t(h_row) * model_dim + col, v);
    }
  } else if (blocks % 4 == 0 || block < blocks) {
    ExpertSlice mat = expert_projection<false>(weights, w.expert, num_shared, hidden_dim, model_dim, format);
    auto store = [&](uint, uint2 pair, uint col, auto v) {
      store_bf16(contributions + size_t(hidden_row(pair)) * model_dim + row + col, v);
    };
    project_staged<MATMUL>(w, mat, hidden, hidden_scales, row, lane, packed_simd8, int8_mxu, hidden_row, store);
  }
}

// Both paths store a projection for each active (token, slot). Accumulate
// them in FP32 in routing order. The tree may leave a slot unwritten.
KERNEL(MoeOutput)(
    const device bfloat4* contributions,
    const device float* expert_scores,
    const device uint* down_output_signs OPTIONAL(format == MoeExpertFormat::MiraiM),
    device bfloat4* output,
    const uint model_dim SPECIALIZE,
    const uzu::moe::MoeExpertFormat format SPECIALIZE,
    const uint num_active SPECIALIZE,
    const bool has_tree_set SPECIALIZE,
    const constant uint& batch_dim,
    uint i AXIS(batch_dim*(model_dim / 4), 128)
) {
  const uint width = model_dim / 4;
  const uint first = i / width * num_active;
  const uint col = i % width;
  float4 sum = 0;
  UZU_UNROLL(16)
  for (uint s = 0; s < num_active; ++s) {
    const uint slot = first + s;
    const float score = expert_scores[slot];
    if (!has_tree_set || score != 0)
      sum = fma(float4(contributions[size_t(slot) * width + col]), score, sum);
  }
  if (format == MoeExpertFormat::MiraiM) {
    sum = hadamard::simdgroup_transform_vector(col % 32, sum, 32);
    sum = hadamard::apply_signs(sum, down_output_signs, col * 4);
  }
  output[i] = bfloat4(sum);
}
