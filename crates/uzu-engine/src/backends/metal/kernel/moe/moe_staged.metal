#include "../common/mega.h"
#include "moe_trellis.h"

// Unified non-persistent staged MoE kernels: pre-M3 (all batches) and M3+ prefill (b > 32).
// Zero grid barriers or grid waits: stages communicate strictly across Metal dispatch boundaries.

using uzu::moe::MoeMatmul;

constexpr bool staged_is_mxu(MoeMatmul matmul) {
  return matmul == MoeMatmul::Mxu16x16x16 || matmul == MoeMatmul::Mxu8x16x16;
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

METAL_FUNC float sym_int8_scale(float max_abs) { return isfinite(max_abs) && max_abs > 0.0f ? max_abs / 127.0f : 1.0f; }

METAL_FUNC int8_t quantize_sym_int8(float v, float scale) {
  return static_cast<int8_t>(clamp(round(v / scale), -127.0f, 127.0f));
}

// Byte offset within a 64-byte group storing {slice0[cy], slice1[cy]} as four uint4 packets for 128-bit loads.
METAL_FUNC uint interleave_u4_offset(uint c) { return ((c >> 3u) & 3u) * 16u + (c >> 5u) * 8u + (c & 7u); }

METAL_FUNC float4 unpack_zp4(ushort zp2) {
  return float4(float(zp2 & 15u), float((zp2 >> 4u) & 15u), float((zp2 >> 8u) & 15u), float(zp2 >> 12u));
}

KERNEL(MoeTrellisRotate)(
    const device bfloat* input,
    const device int* signs,
    device bfloat* output,
    device float* sums,
    const uint dim SPECIALIZE,
    const constant uint& row_count,
    threadgroup float* tgm THREADGROUP((dim / 32).min(32) * 32),
    uint lane THREADS(METAL_SIMD_SIZE),
    uint sg THREADS(4),
    uint row GROUPS(row_count)
) {
  trellis_rotate_row_4sg(
      input + size_t(row) * dim,
      signs,
      output + size_t(row) * dim,
      sums + size_t(row) * 4u,
      tgm,
      dim,
      sg,
      lane
  );
}

KERNEL(MoeTrellisRotateInPlace)(
    device bfloat* data,
    const device int* signs,
    device float* sums,
    const uint dim SPECIALIZE,
    const constant uint& row_count,
    threadgroup float* tgm THREADGROUP((dim / 32).min(32) * 32),
    uint lane THREADS(METAL_SIMD_SIZE),
    uint sg THREADS(4),
    uint row GROUPS(row_count)
) {
  device bfloat* ptr = data + size_t(row) * dim;
  trellis_rotate_row_4sg(ptr, signs, ptr, sums + size_t(row) * 4u, tgm, dim, sg, lane);
}

// Quantize BF16 input to uint4-interleaved symmetric INT8 (G_A=64) and zero down_accum in one pass.
KERNEL(MoeQuantizeInput)(
    const device bfloat* input,
    device int8_t* quantized_input,
    device float2* quantized_input_scales,
    device float* accum,
    const uint model_dim SPECIALIZE,
    const constant uint& batch_dim,
    uint lane THREADS(METAL_SIMD_SIZE),
    uint sg THREADS(4),
    uint tg GROUPS((batch_dim * (model_dim / 64)).div_ceil(4))
) {
  const uint groups_per_row = model_dim / 64u;
  const uint idx = tg * 4u + sg;
  if (idx >= batch_dim * groups_per_row)
    return;
  const uint token = idx / groups_per_row;
  const uint g = idx % groups_per_row;
  const uint c = lane * 2u;
  const size_t base = size_t(token) * model_dim + g * 64u;

  *reinterpret_cast<device float2*>(accum + base + c) = float2(0.0f);

  const bfloat2 pair = *reinterpret_cast<const device bfloat2*>(input + base + c);
  float v0 = float(pair.x), v1 = float(pair.y);
  float s = sym_int8_scale(simd_max(max(fabs(v0), fabs(v1))));
  int8_t q0 = quantize_sym_int8(v0, s);
  int8_t q1 = quantize_sym_int8(v1, s);
  int a_sum = simd_sum(int(q0) + int(q1));
  *reinterpret_cast<device char2*>(quantized_input + base + interleave_u4_offset(c)) = char2(q0, q1);
  if (lane == 0u)
    quantized_input_scales[idx] = float2(s, -float(a_sum));
}

template <uzu::moe::MoeMatmul MATMUL>
VARIANTS(MATMUL, MoeMatmul::SimdMat8x8x8, MoeMatmul::Mxu16x16x16, MoeMatmul::Mxu8x16x16)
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

template <typename InputRow, typename Store>
METAL_FUNC void project_trellis_panel(
    WorkChunk w,
    const device uint* routes,
    TrellisSlice mat,
    const device uint4* input,
    uint row,
    uint lane,
    InputRow input_row,
    Store store
) {
  if (w.chunk_m == 1) {
    uint2 pairs[1] = {w.token_slot(routes, 0)};
    project_trellis_simd<1>(mat, input, pairs, row, lane, input_row, [&](uint, uint r, float v) {
      store(0u, r - row, v);
    });
  } else {
    project_trellis_simd8(routes, w, mat, input, row, 0u, w.chunk_m, lane, input_row, [&](uint t, uint col, float2 v) {
      store(t, col, v.x);
      store(t, col + 1, v.y);
    });
  }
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
        float4 zp4 = unpack_zp4(*reinterpret_cast<const device ushort*>(zp_ptr + r * 8u));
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

// Non-persistent dynamic work-stealing GateUp: fixed `workers` TGs keep stack/TLB footprint tiny (~1 MB)
// and balance skewed routed chunks (<= 32 tokens each) across all cores with zero grid barriers.
template <uzu::moe::MoeMatmul MATMUL>
VARIANTS(MATMUL, MoeMatmul::SimdMat8x8x8, MoeMatmul::Mxu16x16x16, MoeMatmul::Mxu8x16x16)
KERNEL(MoeGateUp)(
    const device uint4* input,
    const constant uzu::moe::MoeWeights& weights,
    const device uint* routes,
    const device uint* chunks_raw OPTIONAL(grouped),
    device atomic_uint* sync_raw,
    const device float2* input_scales OPTIONAL(int8_mxu),
    const device float* column_sums OPTIONAL(format == MoeExpertFormat::MiraiS),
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
    const uint workers AUTOSPECIALIZE(4 * context.gpu_core_count),
    const constant uint& batch_dim,
    threadgroup float* projection THREADGROUP(MATMUL.staged_gate_up_tgm_floats(grouped, int8_mxu)),
    uint worker GROUPS(workers),
    uint lane THREADS(METAL_SIMD_SIZE),
    uint sg THREADS(4)
) {
  constexpr bool MXU = staged_is_mxu(MATMUL);
  constexpr uint CHUNK = MXU ? 32u : 16u;
  const uint blocks = int8_mxu ? (hidden_dim / 64u) : (hidden_dim / 32u);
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

        if constexpr (MXU) {
          if (int8_mxu) {
            uint h_block = block * 64u;
            uint sg_row0 = (sg & 1u) * hidden_dim + h_block + (sg >> 1u) * 32u;
            ExpertSlice mat = expert_projection<true>(weights, w.expert, num_shared, model_dim, 2 * hidden_dim, format);
            constexpr bool FUSED_FP = MATMUL == MoeMatmul::Mxu8x16x16;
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
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint hidden_groups = hidden_dim / 64u;
            const uint dst_cy = (lane >> 3u) * 16u + (lane & 7u);
            device int8_t* hidden_base = reinterpret_cast<device int8_t*>(hidden);
            for (uint t = sg; t < w.chunk_m; t += 4u) {
              uint2 pair = w.token_slot(routes, t);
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
              float s = sym_int8_scale(simd_max(max(fabs(h0), fabs(h1))));
              int8_t q0 = quantize_sym_int8(h0, s);
              int8_t q1 = quantize_sym_int8(h1, s);
              int h_sum = simd_sum(int(q0) + int(q1));
              size_t row = size_t(pair.x) * num_active + pair.y;
              device int8_t* dst = hidden_base + row * hidden_dim + h_block;
              dst[dst_cy] = q0;
              dst[dst_cy + 8u] = q1;
              if (lane == 0u)
                hidden_scales[row * hidden_groups + block] = float2(s, -float(h_sum));
            }
            return;
          }

          uint row = (sg / 2u) * hidden_dim + block * 32u + (sg % 2u) * 16u;
          auto store = [&](uint i, uint col, float4 vals) {
            *reinterpret_cast<threadgroup float4*>(projection + i * 64u + sg * 16u + col) = vals;
          };
          if (format == MoeExpertFormat::MiraiS) {
            auto mat = trellis_projection(weights, w.expert, num_shared, model_dim, 2 * hidden_dim, false, column_sums);
            if (w.chunk_m > 16u)
              project_nax<2>(routes, w, mat, input, row, lane, [](uint2 p) { return p.x; }, store);
            else
              project_nax<1>(routes, w, mat, input, row, lane, [](uint2 p) { return p.x; }, store);
          } else {
            auto mat = expert_projection<true>(weights, w.expert, num_shared, model_dim, 2 * hidden_dim, format);
            if (w.chunk_m > 16u)
              project_nax<2>(routes, w, mat, input, row, lane, [](uint2 p) { return p.x; }, store);
            else
              project_nax<1>(routes, w, mat, input, row, lane, [](uint2 p) { return p.x; }, store);
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
          for (uint t = sg; t < w.chunk_m; t += 4u) {
            uint2 pair = w.token_slot(routes, t);
            uint col = block * 32u + lane;
            auto proj = projection + t * 64u + lane;
            hidden[(size_t(pair.x) * num_active + pair.y) * hidden_dim + col] =
                activate_hidden(proj[0], proj[32], activation, format, weights, hidden_dim, col, lane);
          }
          return;
        }

        if constexpr (!MXU) {
          uint row = (sg / 2u) * hidden_dim + block * 32u + (sg % 2u) * 16u;
          auto store = [&](uint t, uint col, float v) { projection[t * 64u + sg * 16u + col] = v; };
          if (format == MoeExpertFormat::MiraiS) {
            auto mat = trellis_projection(weights, w.expert, num_shared, model_dim, 2 * hidden_dim, false, column_sums);
            project_trellis_panel(w, routes, mat, input, row, lane, [](uint2 p) { return p.x; }, store);
          } else {
            auto mat = expert_projection<true>(weights, w.expert, num_shared, model_dim, 2 * hidden_dim, format);
            project_panel(w, routes, mat, input, row, lane, [](uint2 p) { return p.x; }, store);
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
          for (uint t = sg; t < w.chunk_m; t += 4u) {
            uint2 pair = w.token_slot(routes, t);
            uint col = block * 32u + lane;
            auto proj = projection + t * 64u + lane;
            hidden[(size_t(pair.x) * num_active + pair.y) * hidden_dim + col] =
                activate_hidden(proj[0], proj[32], activation, format, weights, hidden_dim, col, lane);
          }
        }
      }
  );
}

// Non-persistent SIMDgroup work-stealing Down: zero TGM, zero TG barriers, zero grid barriers.
template <uzu::moe::MoeMatmul MATMUL>
VARIANTS(MATMUL, MoeMatmul::SimdMat8x8x8, MoeMatmul::Mxu16x16x16, MoeMatmul::Mxu8x16x16)
KERNEL(MoeDown)(
    const device uint4* hidden,
    const constant uzu::moe::MoeWeights& weights,
    const device uint* routes,
    const device uint* chunks_raw OPTIONAL(grouped),
    device atomic_uint* sync_raw,
    const device float* expert_scores,
    const device float2* hidden_scales OPTIONAL(int8_mxu),
    const device float* column_sums OPTIONAL(format == MoeExpertFormat::MiraiS),
    device atomic_float* accum,
    const uint model_dim SPECIALIZE,
    const uint hidden_dim SPECIALIZE,
    const uint num_shared SPECIALIZE,
    const uint num_active SPECIALIZE,
    const uzu::moe::MoeExpertFormat format SPECIALIZE,
    const bool int8_mxu SPECIALIZE,
    const bool grouped SPECIALIZE,
    const uint workers AUTOSPECIALIZE(4 * context.gpu_core_count),
    const constant uint& batch_dim,
    uint worker GROUPS(workers),
    uint lane THREADS(METAL_SIMD_SIZE),
    uint sg THREADS(4)
) {
  constexpr bool MXU = staged_is_mxu(MATMUL);
  constexpr uint CHUNK = MXU ? 32u : 16u;
  const uint tile_rows = int8_mxu ? 32u : 16u;
  const uint n_tiles = div_ceil(model_dim, tile_rows);
  auto& sync = *reinterpret_cast<device StagedSync*>(sync_raw);
  const device StagedChunk* chunks = reinterpret_cast<const device StagedChunk*>(chunks_raw);
  uint total_chunks =
      grouped
          ? (num_shared * div_ceil(batch_dim, CHUNK) + atomic_load_explicit(&sync.chunk_count, memory_order_relaxed))
          : (batch_dim * num_active);
  uint end = total_chunks * n_tiles;
  if (end == 0)
    return;
  uint total_sgs = workers * 4u;
  uint sg_id = worker * 4u + sg;
  uint step = clamp(end / (total_sgs * 8u), 1u, min(n_tiles, 4u));
  auto hidden_row = [&](uint2 p) { return p.x * num_active + p.y; };

  for_each_work(
      0u,
      end,
      total_sgs,
      sg_id,
      step,
      [&] { return steal_simd_work(&sync.down_queue, step, lane); },
      [&](uint b, bool) {
        WorkChunk w =
            decode_staged_chunk(b, n_tiles, routes, chunks, num_shared, num_active, batch_dim, CHUNK, grouped);
        uint row = w.block_idx * tile_rows;

        if constexpr (MXU) {
          if (int8_mxu) {
            ExpertSlice mat = expert_projection<false>(weights, w.expert, num_shared, hidden_dim, model_dim, format);
            constexpr bool FUSED_FP = MATMUL == MoeMatmul::Mxu8x16x16;
            auto store = [&](uint i, uint col, float4 v0, float4 v1) {
              uint2 p = w.token_slot(routes, i);
              float sc = expert_scores[hidden_row(p)];
              auto dst = accum + size_t(p.x) * model_dim + row + col;
              v0 *= sc;
              v1 *= sc;
              UZU_UNROLL(full)
              for (uint j = 0; j < 4; ++j) {
                atomic_fetch_add_explicit(dst + j, v0[j], memory_order_relaxed);
                atomic_fetch_add_explicit(dst + 16 + j, v1[j], memory_order_relaxed);
              }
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
            return;
          }

          auto store = [&](uint i, uint col, float4 vals) {
            uint2 p = w.token_slot(routes, i);
            vals *= expert_scores[hidden_row(p)];
            auto dst = accum + size_t(p.x) * model_dim + row + col;
            UZU_UNROLL(full)
            for (uint j = 0; j < 4; ++j)
              atomic_fetch_add_explicit(dst + j, vals[j], memory_order_relaxed);
          };
          if (format == MoeExpertFormat::MiraiS) {
            auto mat = trellis_projection(weights, w.expert, num_shared, hidden_dim, model_dim, true, column_sums);
            if (w.chunk_m > 16u)
              project_nax<2>(routes, w, mat, hidden, row, lane, hidden_row, store);
            else
              project_nax<1>(routes, w, mat, hidden, row, lane, hidden_row, store);
          } else {
            auto mat = expert_projection<false>(weights, w.expert, num_shared, hidden_dim, model_dim, format);
            if (w.chunk_m > 16u)
              project_nax<2>(routes, w, mat, hidden, row, lane, hidden_row, store);
            else
              project_nax<1>(routes, w, mat, hidden, row, lane, hidden_row, store);
          }
          return;
        }

        if constexpr (!MXU) {
          auto store = [&](uint t, uint col, float v) {
            uint2 p = w.token_slot(routes, t);
            float contribution = v * expert_scores[hidden_row(p)];
            if (!grouped) {
              atomic_store_explicit(
                  accum + size_t(hidden_row(p)) * model_dim + row + col,
                  contribution,
                  memory_order_relaxed
              );
            } else {
              atomic_fetch_add_explicit(
                  accum + size_t(p.x) * model_dim + row + col,
                  contribution,
                  memory_order_relaxed
              );
            }
          };
          if (format == MoeExpertFormat::MiraiS) {
            auto mat = trellis_projection(weights, w.expert, num_shared, hidden_dim, model_dim, true, column_sums);
            project_trellis_panel(w, routes, mat, hidden, row, lane, hidden_row, store);
          } else {
            auto mat = expert_projection<false>(weights, w.expert, num_shared, hidden_dim, model_dim, format);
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

// Private grouped MiraiM W4A8 path: apply each panel's K64 contribution before loading the next panel.
template <uint PANELS>
METAL_FUNC void project_nax_int8_32x32_l1_panel_immediate(
    WorkChunk w,
    const device uint* routes,
    ExpertSlice mat,
    const device uint4* q_input_u4,
    const device float2* q_scales,
    uint row0,
    uint lane,
    threadgroup float* projection,
    uint sg
) {
  ushort2 cell = lane_cell(lane);
  auto token_row = [&](uint p, uint h) { return p * 16u + cell.x + h * 8u; };
  const uint groups = mat.in_dim / 64u;
  uint group_base[PANELS][2];
  UZU_UNROLL(full)
  for (uint h = 0; h < 2; ++h) {
    UZU_UNROLL(full)
    for (uint p = 0; p < PANELS; ++p) {
      auto pair = w.token_slot(routes, min(token_row(p, h), w.chunk_m - 1u));
      group_base[p][h] = pair.x * groups;
    }
  }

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
    const uint g4 = g * 4u + cell.y;
    UZU_UNROLL(full)
    for (uint p = 0; p < PANELS; ++p) {
      a0[p] = q_input_u4[group_base[p][0] * 4u + g4];
      a1[p] = q_input_u4[group_base[p][1] * 4u + g4];
    }

    auto run_row_tile = [&](uint r, thread Tile<16>(&acc)[PANELS]) {
      const device uint* r_tile = tile_ptr + r * 128u;
      uint4 words =
          w.grouped ? load_cache_control<CachePolicy::BypassL1L2>(reinterpret_cast<const device uint4*>(r_tile) + lane)
                    : load_cache_control<CachePolicy::BypassL1>(reinterpret_cast<const device uint4*>(r_tile) + lane);
      const float4 w_scale = float4(*reinterpret_cast<const device bfloat4*>(sc_ptr + r * 16u));
      const float4 zp4 = unpack_zp4(*reinterpret_cast<const device ushort*>(zp_ptr + r * 8u));

      UZU_UNROLL(full)
      for (uint p = 0; p < PANELS; ++p) {
        I32x8 prod = igemm16x16x16<true, false>(
            uint2(a0[p].x, a1[p].x),
            uint2(words.x & 0x0F0F0F0Fu, words.y & 0x0F0F0F0Fu),
            I32x8(0)
        );
        prod = igemm16x16x16<true, false>(
            uint2(a0[p].y, a1[p].y),
            uint2((words.x >> 4u) & 0x0F0F0F0Fu, (words.y >> 4u) & 0x0F0F0F0Fu),
            prod
        );
        prod = igemm16x16x16<true, false>(
            uint2(a0[p].z, a1[p].z),
            uint2(words.z & 0x0F0F0F0Fu, words.w & 0x0F0F0F0Fu),
            prod
        );
        prod = igemm16x16x16<true, false>(
            uint2(a0[p].w, a1[p].w),
            uint2((words.z >> 4u) & 0x0F0F0F0Fu, (words.w >> 4u) & 0x0F0F0F0Fu),
            prod
        );
        const float2 sa0 = q_scales[group_base[p][0] + g];
        const float2 sa1 = q_scales[group_base[p][1] + g];
        acc[p].lo = fma(w_scale * sa0.x, fma(zp4, sa0.y, float4(prod.lo)), acc[p].lo);
        acc[p].hi = fma(w_scale * sa1.x, fma(zp4, sa1.y, float4(prod.hi)), acc[p].hi);
      }
    };

    run_row_tile(0u, sums0);
    run_row_tile(1u, sums1);
  }

  UZU_UNROLL(full)
  for (uint p = 0; p < PANELS; ++p) {
    UZU_UNROLL(full)
    for (uint h = 0; h < 2; ++h) {
      const uint i = token_row(p, h);
      if (i < w.chunk_m) {
        threadgroup float* dst = projection + i * 128u + sg * 32u + cell.y * 4u;
        *reinterpret_cast<threadgroup float4*>(dst) = h ? sums0[p].hi : sums0[p].lo;
        *reinterpret_cast<threadgroup float4*>(dst + 16u) = h ? sums1[p].hi : sums1[p].lo;
      }
    }
  }
}

KERNEL(MoeGateUpDirect)(
    const device uint4* input,
    const constant uzu::moe::MoeWeights& weights,
    const device uint* routes,
    const device uint* chunks_raw,
    device atomic_uint* sync_raw,
    const device float2* input_scales,
    device bfloat* hidden,
    device float2* hidden_scales,
    const constant uint& batch_size OPTIONAL(batch_dim == 0),
    const uint model_dim SPECIALIZE,
    const uint hidden_dim SPECIALIZE,
    const uint num_shared SPECIALIZE,
    const uint num_active SPECIALIZE,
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
    const uint workers SPECIALIZE,
    const uint batch_dim SPECIALIZE,
    threadgroup float* projection THREADGROUP(32 * 128),
    uint worker GROUPS(workers),
    uint lane THREADS(METAL_SIMD_SIZE),
    uint sg THREADS(4)
) {
  constexpr uint CHUNK = 32u;
  const uint batch = batch_dim == 0u ? batch_size : batch_dim;
  const uint blocks = hidden_dim / 64u;
  auto& sync = *reinterpret_cast<device StagedSync*>(sync_raw);
  const device StagedChunk* chunks = reinterpret_cast<const device StagedChunk*>(chunks_raw);
  const uint total_chunks =
      num_shared * div_ceil(batch, CHUNK) + atomic_load_explicit(&sync.chunk_count, memory_order_relaxed);
  const uint end = total_chunks * blocks;
  if (worker >= end)
    return;

  const WorkChunk w = decode_staged_chunk(worker, blocks, routes, chunks, num_shared, num_active, batch, CHUNK, true);
  const uint h_block = w.block_idx * 64u;
  const uint sg_row0 = (sg & 1u) * hidden_dim + h_block + (sg >> 1u) * 32u;
  const ExpertSlice mat =
      expert_projection<true>(weights, w.expert, num_shared, model_dim, 2u * hidden_dim, MoeExpertFormat::MiraiM);
  if (w.chunk_m > 16u) {
    project_nax_int8_32x32_l1_panel_immediate<2>(w, routes, mat, input, input_scales, sg_row0, lane, projection, sg);
  } else {
    project_nax_int8_32x32_l1_panel_immediate<1>(w, routes, mat, input, input_scales, sg_row0, lane, projection, sg);
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint hidden_groups = hidden_dim / 64u;
  const uint dst_cy = (lane >> 3u) * 16u + (lane & 7u);
  device int8_t* hidden_base = reinterpret_cast<device int8_t*>(hidden);
  const ExpertActivation activation{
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
  for (uint t = sg; t < w.chunk_m; t += 4u) {
    const uint2 pair = w.token_slot(routes, t);
    threadgroup float* row_tgm = projection + t * 128u + lane;
    const float h0 = activate_hidden_f32(
        row_tgm[0],
        row_tgm[32],
        activation,
        MoeExpertFormat::MiraiM,
        weights,
        hidden_dim,
        h_block + lane,
        lane
    );
    const float h1 = activate_hidden_f32(
        row_tgm[64],
        row_tgm[96],
        activation,
        MoeExpertFormat::MiraiM,
        weights,
        hidden_dim,
        h_block + 32u + lane,
        lane
    );
    const float scale = sym_int8_scale(simd_max(max(fabs(h0), fabs(h1))));
    const int8_t q0 = quantize_sym_int8(h0, scale);
    const int8_t q1 = quantize_sym_int8(h1, scale);
    const int h_sum = simd_sum(int(q0) + int(q1));
    const size_t row = size_t(pair.x) * num_active + pair.y;
    device int8_t* dst = hidden_base + row * hidden_dim + h_block;
    dst[dst_cy] = q0;
    dst[dst_cy + 8u] = q1;
    if (lane == 0u)
      hidden_scales[row * hidden_groups + w.block_idx] = float2(scale, -float(h_sum));
  }
}
