#pragma once

#include <metal_simdgroup_matrix>
#include <metal_stdlib>
#include "../common/cache_control.h"
#include "../common/defines.h"
#include "../common/dsl.h"
#include "../common/nax.h"
#include "../common/sigmoid.h"
#include "../common/unpack.h"
#include "../generated/gated_residual.h"
#include "../generated/matmul.h"
#include "../hadamard_transform/hadamard_transform.h"

using namespace metal;
using uzu::gated_residual::GatedResidualBatchTier;
using uzu::gated_residual::GatedResidualWeightsFormat;
using uzu::matmul::MetalMatmul;

#define GR_SIMDGROUPS 4

namespace uzu::gated_residual {

constant constexpr uint GR_GROUP_SIZE = 64;

constexpr bool gr_is_mxu(MetalMatmul matmul) {
  return matmul == MetalMatmul::Mxu16x16x16 || matmul == MetalMatmul::Mxu8x16x16;
}

METAL_FUNC ushort2 gr_nax_cell(uint lane) {
  return ushort2(((lane & 16u) >> 2) | ((lane >> 1) & 3u), ((lane & 8u) >> 2) | (lane & 1u));
}

// Unpack 4 packed unsigned bytes (biased by +128) to centered half4 [-128, +127] (Simd fallback only).
METAL_FUNC half4 gr_unpack_u8_centered(uint word) { return unpack_word_i8_to_f16(word ^ 0x80808080u); }

template <typename Ptr>
METAL_FUNC uint4 gr_load_uint4(Ptr base, size_t pkt_idx) {
  if constexpr (metal::is_same_v<Ptr, coherent(device) device bfloat*> ||
                metal::is_same_v<Ptr, const coherent(device) device bfloat*> ||
                metal::is_same_v<Ptr, coherent(device) device void*> ||
                metal::is_same_v<Ptr, const coherent(device) device void*>) {
    return reinterpret_cast<const coherent(device) device uint4*>(base)[pkt_idx];
  } else {
    return reinterpret_cast<const device uint4*>(base)[pkt_idx];
  }
}

template <typename Ptr>
METAL_FUNC void gr_store_uint4(Ptr base, size_t pkt_idx, uint4 val) {
  if constexpr (metal::is_same_v<Ptr, coherent(device) device bfloat*> ||
                metal::is_same_v<Ptr, coherent(device) device void*>) {
    reinterpret_cast<coherent(device) device uint4*>(base)[pkt_idx] = val;
  } else {
    reinterpret_cast<device uint4*>(base)[pkt_idx] = val;
  }
}

template <typename Ptr>
METAL_FUNC void gr_store_uint(Ptr base, size_t word_idx, uint val) {
  if constexpr (metal::is_same_v<Ptr, coherent(device) device void*>) {
    reinterpret_cast<coherent(device) device uint*>(base)[word_idx] = val;
  } else {
    reinterpret_cast<device uint*>(base)[word_idx] = val;
  }
}

template <typename Ptr>
METAL_FUNC float2 gr_load_f32x2(Ptr base, size_t idx) {
  if constexpr (metal::is_same_v<Ptr, coherent(device) device float*> ||
                metal::is_same_v<Ptr, const coherent(device) device float*>) {
    return *reinterpret_cast<const coherent(device) device float2*>(base + idx);
  } else {
    return *reinterpret_cast<const device float2*>(base + idx);
  }
}

// Quantize a float4 inside a 16-lane G64 group (16 lanes x 4 elems = 64 elems) into signed int8
// stored in igemm-native [g, cell.y (0..3), sub (0..3)] layout using a simd_shuffle transpose so all
// 16 lanes perform ONE 100% coalesced 64-byte coherent store!
template <typename DstPtr, typename ScPtr>
METAL_FUNC void gr_quant_store_g64_vec4(
    float4 r,
    DstPtr dst_i8,
    ScPtr dst_scales,
    uint tok,
    uint g,
    uint total_k_groups,
    uint lane
) {
  float amax = max(max(abs(r.x), abs(r.y)), max(abs(r.z), abs(r.w)));
  amax = max(amax, simd_shuffle_xor(amax, 1));
  amax = max(amax, simd_shuffle_xor(amax, 2));
  amax = max(amax, simd_shuffle_xor(amax, 4));
  amax = max(amax, simd_shuffle_xor(amax, 8));
  const float scale = amax > 0.0f ? (amax / 127.0f) : 0.0f;
  const float inv_scale = amax > 0.0f ? (127.0f / amax) : 0.0f;
  const char4 q = char4(rint(clamp(r * inv_scale, -127.0f, 127.0f)));
  const uint l16 = lane & 15u;
  const uint src_lane = (lane & ~15u) | ((l16 & 3u) << 2) | (l16 >> 2);
  const uint q_coalesced = simd_shuffle(as_type<uint>(q), src_lane);
  const size_t word_idx = (size_t(tok) * total_k_groups + g) * 16u + l16;
  gr_store_uint(dst_i8, word_idx, q_coalesced);
  if (l16 == 0u) {
    dst_scales[size_t(tok) * total_k_groups + g] = scale;
  }
}

template <typename Ptr>
METAL_FUNC void gr_store_uint2(Ptr base, size_t pair_idx, uint2 val) {
  if constexpr (metal::is_same_v<Ptr, coherent(device) device void*>) {
    reinterpret_cast<coherent(device) device uint2*>(base)[pair_idx] = val;
  } else {
    reinterpret_cast<device uint2*>(base)[pair_idx] = val;
  }
}

// Quantize a float4 inside an 8-lane H32 block (8 lanes x 4 elems = 32 elems) into signed int8
// packed in igemm-native [tok, g = blk>>1, cell.y (0..3), blk&1] uint2 slots so W_up reads ONE single uint4!
// When SINGLE_TOK is true, only lanes 0..3 write (1 token per SG); otherwise all 4 8-lane sub-tokens write.
template <bool SINGLE_TOK = false, typename DstPtr, typename ScPtr>
METAL_FUNC void gr_quant_store_g32_vec4(
    float4 h,
    DstPtr dst_i8,
    ScPtr dst_scales,
    uint tok,
    uint blk,
    uint down_blocks,
    uint lane
) {
  float amax = max(max(abs(h.x), abs(h.y)), max(abs(h.z), abs(h.w)));
  amax = max(amax, simd_shuffle_xor(amax, 1));
  amax = max(amax, simd_shuffle_xor(amax, 2));
  amax = max(amax, simd_shuffle_xor(amax, 4));
  const float scale = amax > 0.0f ? (amax / 127.0f) : 0.0f;
  const float inv_scale = amax > 0.0f ? (127.0f / amax) : 0.0f;
  const uint q = as_type<uint>(char4(rint(clamp(h * inv_scale, -127.0f, 127.0f))));
  const uint q_hi = simd_shuffle_xor(q, 4);
  const uint lane8 = lane & 7u;
  if (SINGLE_TOK ? (lane < 4u) : (lane8 < 4u)) {
    const uint g = blk >> 1;
    const uint num_g = down_blocks >> 1;
    const size_t pair_idx = ((size_t(tok) * num_g + g) * 4u + lane8) * 2u + (blk & 1u);
    gr_store_uint2(dst_i8, pair_idx, uint2(q, q_hi));
    if (SINGLE_TOK ? (lane == 0u) : (lane8 == 0u)) {
      dst_scales[size_t(tok) * down_blocks + blk] = scale;
    }
  }
}

// Generic per-stream RMSNorm (+ optional fused pending write + optional H32 + optional G64 int8 quant for MXU).
template <uint NUM_SGS, bool INT8, bool QUANT_I8, typename XnPtr, typename XnRotPtr, typename ScPtr>
METAL_FUNC void gr_norm_stream(
    device bfloat* stream,
    const device float* prev_write_gates,
    const device bfloat* prev_update,
    bool has_pending_write,
    const device float* norm_scales,
    const device uint* down_input_signs,
    XnPtr xn,
    XnRotPtr xn_rot,
    ScPtr xn_rot_scales,
    uint token,
    uint s,
    uint model_dim,
    uint stream_count,
    float norm_epsilon,
    float norm_scale_offset,
    threadgroup float* sg_sq,
    uint sg,
    uint lane
) {
  const size_t row_off = (size_t(token) * stream_count + s) * model_dim;
  const size_t upd_off = size_t(token) * model_dim;
  const uint scale_off = s * model_dim;
  const uint total_k_groups = (stream_count * model_dim) / GR_GROUP_SIZE;
  const uint vec_blocks = model_dim / 128u;
  const float prev_gate = has_pending_write ? prev_write_gates[size_t(token) * stream_count + s] : 0.0f;

  auto load_and_maybe_write = [&](uint ch) -> float4 {
    const float4 cur = float4(*reinterpret_cast<const device bfloat4*>(stream + row_off + ch));
    if (has_pending_write) {
      const float4 upd = float4(*reinterpret_cast<const device bfloat4*>(prev_update + upd_off + ch));
      const bfloat4 updated = bfloat4(fma(prev_gate, upd, cur));
      *reinterpret_cast<device bfloat4*>(stream + row_off + ch) = updated;
      return float4(updated);
    }
    return cur;
  };

  float sq = 0.0f;
  for (uint vb = sg; vb < vec_blocks; vb += NUM_SGS) {
    const uint ch = vb * 128u + lane * 4u;
    const float4 v = load_and_maybe_write(ch);
    sq += dot(v, v);
  }
  if ((model_dim % 128u) != 0u && sg == 0) {
    const uint ch = vec_blocks * 128u + lane * 4u;
    if (ch < model_dim) {
      const float4 v = load_and_maybe_write(ch);
      sq += dot(v, v);
    }
  }
  sq = simd_sum(sq);
  if (lane == 0)
    sg_sq[sg] = sq;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float total_sq = 0.0f;
  UZU_UNROLL(full)
  for (uint g = 0; g < NUM_SGS; ++g)
    total_sq += sg_sq[g];
  const float inv_rms = rsqrt(total_sq / float(model_dim) + norm_epsilon);

  auto finish_ch = [&](uint ch) {
    const float4 raw = float4(*reinterpret_cast<const device bfloat4*>(stream + row_off + ch));
    const float4 sc = *reinterpret_cast<const device float4*>(norm_scales + scale_off + ch) + norm_scale_offset;
    const bfloat4 normed = bfloat4(raw * (inv_rms * sc));
    if constexpr (metal::is_same_v<XnPtr, coherent(device) device bfloat*>) {
      *reinterpret_cast<coherent(device) device bfloat4*>(xn + row_off + ch) = normed;
    } else {
      *reinterpret_cast<device bfloat4*>(xn + row_off + ch) = normed;
    }
    if constexpr (INT8) {
      float4 r = hadamard::apply_signs(float4(normed), down_input_signs, scale_off + ch);
      hadamard::simdgroup_transform<4, 8>(ushort(lane), reinterpret_cast<thread float*>(&r));
      if constexpr (QUANT_I8) {
        const uint g = (scale_off + ch) / GR_GROUP_SIZE;
        gr_quant_store_g64_vec4(r, xn_rot, xn_rot_scales, token, g, total_k_groups, lane);
      } else {
        const bfloat4 r_bf = bfloat4(r);
        if constexpr (metal::is_same_v<XnRotPtr, coherent(device) device void*>) {
          *reinterpret_cast<coherent(device) device bfloat4*>(
              reinterpret_cast<coherent(device) device bfloat*>(xn_rot) + row_off + ch
          ) = r_bf;
        } else {
          *reinterpret_cast<device bfloat4*>(reinterpret_cast<device bfloat*>(xn_rot) + row_off + ch) = r_bf;
        }
      }
    }
  };

  for (uint vb = sg; vb < vec_blocks; vb += NUM_SGS) {
    finish_ch(vb * 128u + lane * 4u);
  }
  if ((model_dim % 128u) != 0u && sg == 0) {
    const uint ch = vec_blocks * 128u + lane * 4u;
    if (ch < model_dim)
      finish_ch(ch);
  }
}

// ============================================================================
// Core W8A8 NAX igemm accumulators for one G64 group (64 K-elements = 4 K-steps of 16):
// - gr_nax_i8_mma_g64: 1 activation scale per G64 group (W_down).
// - gr_nax_i8_mma_g32: 2 activation scales per G64 group, 1 per H32 half (W_up).
template <bool HALF_M, bool NARROW_M6>
METAL_FUNC void gr_nax_i8_mma_g64(
    uint4 a0,
    uint4 a1,
    float as0,
    float as1,
    uint4 u0,
    uint4 u1,
    float4 ws,
    thread F32x8& acc
) {
  if constexpr (NARROW_M6 && HALF_M) {
    I32x4 c = igemm8x16x16(a0.x, uint2(u0.x, u1.x), I32x4(0));
    c = igemm8x16x16(a0.y, uint2(u0.y, u1.y), c);
    c = igemm8x16x16(a0.z, uint2(u0.z, u1.z), c);
    F32x4 cf = igemm8x16x16_fp(a0.w, uint2(u0.w, u1.w), c);
    acc.lo = fma(as0 * ws, cf, acc.lo);
  } else if constexpr (NARROW_M6) {
    I32x8 c = igemm16x16x16(uint2(a0.x, a1.x), uint2(u0.x, u1.x), I32x8(0));
    c = igemm16x16x16(uint2(a0.y, a1.y), uint2(u0.y, u1.y), c);
    c = igemm16x16x16(uint2(a0.z, a1.z), uint2(u0.z, u1.z), c);
    F32x8 cf = igemm16x16x16_fp(uint2(a0.w, a1.w), uint2(u0.w, u1.w), c);
    acc.lo = fma(as0 * ws, cf.lo, acc.lo);
    acc.hi = fma(as1 * ws, cf.hi, acc.hi);
  } else {
    I32x8 c = igemm16x16x16(uint2(a0.x, a1.x), uint2(u0.x, u1.x), I32x8(0));
    c = igemm16x16x16(uint2(a0.y, a1.y), uint2(u0.y, u1.y), c);
    c = igemm16x16x16(uint2(a0.z, a1.z), uint2(u0.z, u1.z), c);
    c = igemm16x16x16(uint2(a0.w, a1.w), uint2(u0.w, u1.w), c);
    acc.lo = fma(as0 * ws, float4(c.lo), acc.lo);
    if constexpr (!HALF_M)
      acc.hi = fma(as1 * ws, float4(c.hi), acc.hi);
  }
}

template <bool HALF_M, bool NARROW_M6>
METAL_FUNC void gr_nax_i8_mma_g32(
    uint4 a0,
    uint4 a1,
    float2 as0,
    float2 as1,
    uint4 u0,
    uint4 u1,
    float4 ws,
    thread F32x8& acc
) {
  if constexpr (NARROW_M6 && HALF_M) {
    I32x4 c0 = igemm8x16x16(a0.x, uint2(u0.x, u1.x), I32x4(0));
    F32x4 f0 = igemm8x16x16_fp(a0.y, uint2(u0.y, u1.y), c0);
    I32x4 c1 = igemm8x16x16(a0.z, uint2(u0.z, u1.z), I32x4(0));
    F32x4 f1 = igemm8x16x16_fp(a0.w, uint2(u0.w, u1.w), c1);
    acc.lo = fma(as0.x * ws, f0, fma(as0.y * ws, f1, acc.lo));
  } else if constexpr (NARROW_M6) {
    I32x8 c0 = igemm16x16x16(uint2(a0.x, a1.x), uint2(u0.x, u1.x), I32x8(0));
    F32x8 f0 = igemm16x16x16_fp(uint2(a0.y, a1.y), uint2(u0.y, u1.y), c0);
    I32x8 c1 = igemm16x16x16(uint2(a0.z, a1.z), uint2(u0.z, u1.z), I32x8(0));
    F32x8 f1 = igemm16x16x16_fp(uint2(a0.w, a1.w), uint2(u0.w, u1.w), c1);
    acc.lo = fma(as0.x * ws, f0.lo, fma(as0.y * ws, f1.lo, acc.lo));
    acc.hi = fma(as1.x * ws, f0.hi, fma(as1.y * ws, f1.hi, acc.hi));
  } else {
    I32x8 c0 = igemm16x16x16(uint2(a0.x, a1.x), uint2(u0.x, u1.x), I32x8(0));
    c0 = igemm16x16x16(uint2(a0.y, a1.y), uint2(u0.y, u1.y), c0);
    I32x8 c1 = igemm16x16x16(uint2(a0.z, a1.z), uint2(u0.z, u1.z), I32x8(0));
    c1 = igemm16x16x16(uint2(a0.w, a1.w), uint2(u0.w, u1.w), c1);
    acc.lo = fma(as0.x * ws, float4(c0.lo), fma(as0.y * ws, float4(c1.lo), acc.lo));
    if constexpr (!HALF_M)
      acc.hi = fma(as1.x * ws, float4(c0.hi), fma(as1.y * ws, float4(c1.hi), acc.hi));
  }
}

// Accumulate one preloaded G64 W8A8 NAX group into `acc`.
template <bool HALF_M, bool NARROW_M6, typename APtr, typename AScPtr>
METAL_FUNC void gr_nax_i8_accum_group(
    APtr act_i8,
    AScPtr act_scales,
    size_t a_row0,
    size_t a_row1,
    size_t sc_row0,
    size_t sc_row1,
    uint g,
    uint cell_y,
    uint4 u0,
    uint4 u1,
    float4 ws,
    thread F32x8& acc
) {
  const uint ap = g * 4u + cell_y;
  const uint4 a0 = gr_load_uint4(act_i8, a_row0 + ap);
  const uint4 a1 = HALF_M ? a0 : gr_load_uint4(act_i8, a_row1 + ap);
  const float as0 = act_scales[sc_row0 + g];
  const float as1 = HALF_M ? as0 : act_scales[sc_row1 + g];
  gr_nax_i8_mma_g64<HALF_M, NARROW_M6>(a0, a1, as0, as1, u0, u1, ws, acc);
}

// W8A8 NAX igemm16x16x16 projection (132 TOPS, ZERO weight unpack ALU!):
// - Weights pre-packed as [out_dim / 16, in_dim / 64, 16, 4 uint4s] signed int8 (XOR 0x80 applied on load),
//   where lane (cell.x, cell.y) uint4 holds [.x = 0..15, .y = 16..31, .z = 32..47, .w = 48..63]!
// - Activations stored in matching [batch, in_dim / 64, 4 uint4s] signed int8 layout -> ONE uint4 load!
// - G32_ACT_SCALES == false (W_down): 1 activation scale per G64 group.
// - G32_ACT_SCALES == true  (W_up):   2 activation scales per G64 group (1 per H32 block).
// ============================================================================
template <
    uint PANELS,
    uint N_TILES,
    CachePolicy W_POLICY,
    bool G32_ACT_SCALES,
    bool HALF_M = false,
    bool UNROLL_G2 = false,
    bool NARROW_M6 = false,
    typename APtr,
    typename AScPtr>
METAL_FUNC void gr_project_nax_i8(
    APtr act_i8,
    AScPtr act_scales,
    const device void* weights_raw,
    const device bfloat* w_scales,
    uint tok_base,
    uint batch_dim,
    uint row0,
    uint out_dim,
    uint in_dim,
    uint g_begin,
    uint g_end,
    uint lane,
    thread F32x8 (&sums)[PANELS][N_TILES]
) {
  const ushort2 cell = gr_nax_cell(lane);
  const uint num_g = in_dim / GR_GROUP_SIZE;
  const uint a_pkts_per_row = num_g * 4u;
  const uint a_sc_stride = G32_ACT_SCALES ? (in_dim / 32u) : num_g;
  const uint tile_n0 = row0 / 16u;

  uint a_row0[PANELS], a_row1[PANELS];
  uint sc_row0[PANELS], sc_row1[PANELS];
  UZU_UNROLL(full)
  for (uint p = 0; p < PANELS; ++p) {
    const uint t0 = min(tok_base + p * 16u + cell.x, batch_dim - 1u);
    a_row0[p] = t0 * a_pkts_per_row;
    sc_row0[p] = t0 * a_sc_stride;
    if constexpr (!HALF_M) {
      const uint t1 = min(tok_base + p * 16u + cell.x + 8u, batch_dim - 1u);
      a_row1[p] = t1 * a_pkts_per_row;
      sc_row1[p] = t1 * a_sc_stride;
    } else {
      a_row1[p] = a_row0[p];
      sc_row1[p] = sc_row0[p];
    }
  }

  UZU_UNROLL(full)
  for (uint p = 0; p < PANELS; ++p) {
    UZU_UNROLL(full)
    for (uint n = 0; n < N_TILES; ++n)
      sums[p][n] = F32x8(0.0f);
  }

  const auto* w_pkts = static_cast<const device uint4*>(weights_raw);
  const uint lane_u0 = cell.x * 4u + cell.y;
  const uint lane_u1 = (cell.x + 8u) * 4u + cell.y;

  uint g = g_begin;
  if constexpr (UNROLL_G2 && N_TILES == 1u && PANELS == 1u && !G32_ACT_SCALES) {
    for (; g + 1u < g_end; g += 2u) {
      const uint tb0 = (tile_n0 * num_g + g) * 64u;
      const uint tb1 = tb0 + 64u;
      const uint4 u0_a = load_cache_control<W_POLICY>(w_pkts + tb0 + lane_u0);
      const uint4 u1_a = load_cache_control<W_POLICY>(w_pkts + tb0 + lane_u1);
      const uint4 u0_b = load_cache_control<W_POLICY>(w_pkts + tb1 + lane_u0);
      const uint4 u1_b = load_cache_control<W_POLICY>(w_pkts + tb1 + lane_u1);
      const float4 ws_a = float4(*reinterpret_cast<const device bfloat4*>(w_scales + g * out_dim + row0 + cell.y * 4u));
      const float4 ws_b =
          float4(*reinterpret_cast<const device bfloat4*>(w_scales + (g + 1u) * out_dim + row0 + cell.y * 4u));

      gr_nax_i8_accum_group<HALF_M, NARROW_M6>(
          act_i8,
          act_scales,
          a_row0[0],
          a_row1[0],
          sc_row0[0],
          sc_row1[0],
          g,
          cell.y,
          u0_a,
          u1_a,
          ws_a,
          sums[0][0]
      );
      gr_nax_i8_accum_group<HALF_M, NARROW_M6>(
          act_i8,
          act_scales,
          a_row0[0],
          a_row1[0],
          sc_row0[0],
          sc_row1[0],
          g + 1u,
          cell.y,
          u0_b,
          u1_b,
          ws_b,
          sums[0][0]
      );
    }
  }

  // Note: when g_end - g_begin is a small compile-time constant (e.g. 4 in Mega W_down & W_up!),
  // unrolling lets the GPU issue weight loads across iterations in parallel (hiding DRAM latency!).
  for (; g < g_end; ++g) {
    uint4 u0[N_TILES], u1[N_TILES];
    float4 ws[N_TILES];
    UZU_UNROLL(full)
    for (uint n = 0; n < N_TILES; ++n) {
      const uint tb = ((tile_n0 + n) * num_g + g) * 64u;
      u0[n] = load_cache_control<W_POLICY>(w_pkts + tb + lane_u0);
      u1[n] = load_cache_control<W_POLICY>(w_pkts + tb + lane_u1);
      ws[n] = float4(*reinterpret_cast<const device bfloat4*>(w_scales + g * out_dim + row0 + n * 16u + cell.y * 4u));
    }

    const uint ap = g * 4u + cell.y;
    if constexpr (!G32_ACT_SCALES) {
      constexpr bool LOADS_BEFORE_MMAS = N_TILES > 1u && !NARROW_M6;
      uint4 a0[PANELS], a1[PANELS];
      float as0[PANELS], as1[PANELS];
      auto load_panel = [&](uint p) {
        a0[p] = gr_load_uint4(act_i8, a_row0[p] + ap);
        a1[p] = HALF_M ? a0[p] : gr_load_uint4(act_i8, a_row1[p] + ap);
        as0[p] = act_scales[sc_row0[p] + g];
        as1[p] = HALF_M ? as0[p] : act_scales[sc_row1[p] + g];
      };
      auto mma_panel = [&](uint p) {
        UZU_UNROLL(full)
        for (uint n = 0; n < N_TILES; ++n)
          gr_nax_i8_mma_g64<HALF_M, NARROW_M6>(a0[p], a1[p], as0[p], as1[p], u0[n], u1[n], ws[n], sums[p][n]);
      };
      if constexpr (LOADS_BEFORE_MMAS) {
        UZU_UNROLL(full)
        for (uint p = 0; p < PANELS; ++p)
          load_panel(p);
        UZU_UNROLL(full)
        for (uint p = 0; p < PANELS; ++p)
          mma_panel(p);
      } else {
        UZU_UNROLL(full)
        for (uint p = 0; p < PANELS; ++p) {
          load_panel(p);
          mma_panel(p);
        }
      }
    } else {
      UZU_UNROLL(full)
      for (uint p = 0; p < PANELS; ++p) {
        const uint4 a0 = gr_load_uint4(act_i8, a_row0[p] + ap);
        const uint4 a1 = HALF_M ? a0 : gr_load_uint4(act_i8, a_row1[p] + ap);
        const float2 as0 = gr_load_f32x2(act_scales, sc_row0[p] + g * 2u);
        const float2 as1 = HALF_M ? as0 : gr_load_f32x2(act_scales, sc_row1[p] + g * 2u);
        UZU_UNROLL(full)
        for (uint n = 0; n < N_TILES; ++n)
          gr_nax_i8_mma_g32<HALF_M, NARROW_M6>(a0, a1, as0, as1, u0[n], u1[n], ws[n], sums[p][n]);
      }
    }
  }
}

// BF16 NAX fgemm16x16x16 projection over contiguous 16x64 NAX-tiled BF16 weights.
template <uint PANELS, uint N_TILES, CachePolicy W_POLICY, bool HALF_M = false, typename APtr>
METAL_FUNC void gr_project_nax_bf16(
    APtr act,
    const device void* weights_raw,
    uint tok_base,
    uint batch_dim,
    uint row0,
    uint in_dim,
    uint g_begin,
    uint g_end,
    uint lane,
    thread F32x8 (&sums)[PANELS][N_TILES]
) {
  const ushort2 cell = gr_nax_cell(lane);
  const uint packets_per_row = in_dim / 8u;
  const uint num_g = in_dim / GR_GROUP_SIZE;
  const uint tile_n0 = row0 / 16u;

  size_t a_row0[PANELS], a_row1[PANELS];
  UZU_UNROLL(full)
  for (uint p = 0; p < PANELS; ++p) {
    const uint t0 = min(tok_base + p * 16u + cell.x, batch_dim - 1u);
    a_row0[p] = size_t(t0) * packets_per_row;
    if constexpr (!HALF_M) {
      const uint t1 = min(tok_base + p * 16u + cell.x + 8u, batch_dim - 1u);
      a_row1[p] = size_t(t1) * packets_per_row;
    } else {
      a_row1[p] = a_row0[p];
    }
  }

  UZU_UNROLL(full)
  for (uint p = 0; p < PANELS; ++p) {
    UZU_UNROLL(full)
    for (uint n = 0; n < N_TILES; ++n)
      sums[p][n] = F32x8(0.0f);
  }

  const auto* w_pkts = static_cast<const device uint4*>(weights_raw);
  const uint lane_u0 = cell.x * 4u + cell.y;
  const uint lane_u1 = (cell.x + 8u) * 4u + cell.y;

  for (uint g = g_begin; g < g_end; ++g) {
    if constexpr (N_TILES == 1u) {
      const size_t hb0 = ((size_t(tile_n0) * num_g + g) * 2u) * 64u;
      const size_t hb1 = hb0 + 64u;
      const BF16x8 b0_0 = as_type<BF16x8>(load_cache_control<W_POLICY>(w_pkts + hb0 + lane_u0));
      const BF16x8 b1_0 = as_type<BF16x8>(load_cache_control<W_POLICY>(w_pkts + hb0 + lane_u1));
      const BF16x8 b0_1 = as_type<BF16x8>(load_cache_control<W_POLICY>(w_pkts + hb1 + lane_u0));
      const BF16x8 b1_1 = as_type<BF16x8>(load_cache_control<W_POLICY>(w_pkts + hb1 + lane_u1));

      const uint pkt0 = g * 8u + cell.y;
      const uint pkt1 = pkt0 + 4u;
      UZU_UNROLL(full)
      for (uint p = 0; p < PANELS; ++p) {
        const BF16x8 a0 = as_type<BF16x8>(gr_load_uint4(act, a_row0[p] + pkt0));
        const BF16x8 a1 = HALF_M ? a0 : as_type<BF16x8>(gr_load_uint4(act, a_row1[p] + pkt0));
        sums[p][0] = fgemm16x16x16(BF16x8(a0.lo, a1.lo), BF16x8(b0_0.lo, b1_0.lo), sums[p][0]);
        sums[p][0] = fgemm16x16x16(BF16x8(a0.hi, a1.hi), BF16x8(b0_0.hi, b1_0.hi), sums[p][0]);
      }
      UZU_UNROLL(full)
      for (uint p = 0; p < PANELS; ++p) {
        const BF16x8 a0 = as_type<BF16x8>(gr_load_uint4(act, a_row0[p] + pkt1));
        const BF16x8 a1 = HALF_M ? a0 : as_type<BF16x8>(gr_load_uint4(act, a_row1[p] + pkt1));
        sums[p][0] = fgemm16x16x16(BF16x8(a0.lo, a1.lo), BF16x8(b0_1.lo, b1_1.lo), sums[p][0]);
        sums[p][0] = fgemm16x16x16(BF16x8(a0.hi, a1.hi), BF16x8(b0_1.hi, b1_1.hi), sums[p][0]);
      }
    } else {
      UZU_UNROLL(full)
      for (uint h = 0; h < 2u; ++h) {
        const uint pkt = g * 8u + h * 4u + cell.y;
        BF16x8 b0[N_TILES], b1[N_TILES];
        UZU_UNROLL(full)
        for (uint n = 0; n < N_TILES; ++n) {
          const size_t half_base = ((size_t(tile_n0 + n) * num_g + g) * 2u + h) * 64u;
          b0[n] = as_type<BF16x8>(load_cache_control<W_POLICY>(w_pkts + half_base + lane_u0));
          b1[n] = as_type<BF16x8>(load_cache_control<W_POLICY>(w_pkts + half_base + lane_u1));
        }
        UZU_UNROLL(full)
        for (uint p = 0; p < PANELS; ++p) {
          const BF16x8 a0 = as_type<BF16x8>(gr_load_uint4(act, a_row0[p] + pkt));
          const BF16x8 a1 = HALF_M ? a0 : as_type<BF16x8>(gr_load_uint4(act, a_row1[p] + pkt));
          UZU_UNROLL(full)
          for (uint n = 0; n < N_TILES; ++n) {
            sums[p][n] = fgemm16x16x16(BF16x8(a0.lo, a1.lo), BF16x8(b0[n].lo, b1[n].lo), sums[p][n]);
            sums[p][n] = fgemm16x16x16(BF16x8(a0.hi, a1.hi), BF16x8(b0[n].hi, b1[n].hi), sums[p][n]);
          }
        }
      }
    }
  }
}

// Fast 128-bit vectorized SIMD dot-product for pre-M5 GPUs at b <= 2 (uses original row-major weights).
// When g_end - g_begin == 4 (both W_down and W_up in Mega), processes 2 rows in parallel across all 32 lanes
// (16 lanes/row x uint4 = 256 B contiguous burst per row, zero idle lanes).
template <uint MAX_M, bool INT8, CachePolicy W_POLICY, typename APtr>
METAL_FUNC void gr_project_rows_simd(
    APtr act,
    const device void* weights_raw,
    const device bfloat* scales,
    uint tok_base,
    uint tok_count,
    uint row0,
    uint row_count,
    uint out_dim,
    uint in_dim,
    uint g_begin,
    uint g_end,
    uint lane,
    threadgroup float* dst_tgm,
    uint dst_row_stride
) {
  const uint pkts_per_row = in_dim / 8u;

  if constexpr (INT8) {
    const uint w_u4_stride = in_dim / 16u;
    if ((g_end - g_begin) == 4u && (row_count & 1u) == 0u) {
      const uint r_lane = lane >> 4; // 0..1 (2 rows/iter!)
      const uint sub = lane & 15u;   // 0..15 (4 groups x 4 uint4s = 64 elements x 4)
      const uint g = g_begin + (sub >> 2);
      const uint q = sub & 3u;
      const uint pkt = g * 8u + q * 2u;

      for (uint r = 0; r < row_count; r += 2u) {
        const uint row = row0 + r + r_lane;
        const auto* w_pkts = static_cast<const device uint4*>(weights_raw) + size_t(row) * w_u4_stride;
        const uint4 raw = load_cache_control<W_POLICY>(w_pkts + g * 4u + q);
        const float sc = float(scales[size_t(g) * out_dim + row]);
        const float4 w0 = float4(gr_unpack_u8_centered(raw.x)) * sc;
        const float4 w1 = float4(gr_unpack_u8_centered(raw.y)) * sc;
        const float4 w2 = float4(gr_unpack_u8_centered(raw.z)) * sc;
        const float4 w3 = float4(gr_unpack_u8_centered(raw.w)) * sc;

        UZU_UNROLL(full)
        for (uint t = 0; t < MAX_M; ++t) {
          if (t < tok_count) {
            const size_t a_off = size_t(tok_base + t) * pkts_per_row + pkt;
            const uint4 x01 = gr_load_uint4(act, a_off);
            const uint4 x23 = gr_load_uint4(act, a_off + 1u);
            float v = dot(w0, float4(as_type<bfloat4>(x01.xy))) + dot(w1, float4(as_type<bfloat4>(x01.zw))) +
                      dot(w2, float4(as_type<bfloat4>(x23.xy))) + dot(w3, float4(as_type<bfloat4>(x23.zw)));
            v += simd_shuffle_xor(v, 8);
            v += simd_shuffle_xor(v, 4);
            v += simd_shuffle_xor(v, 2);
            v += simd_shuffle_xor(v, 1);
            if (sub == 0u)
              dst_tgm[t * dst_row_stride + r + r_lane] = v;
          }
        }
      }
      return;
    }

    const uint grp_lane = lane >> 2;
    const uint sub_lane = lane & 3u;
    for (uint r = 0; r < row_count; ++r) {
      const uint row = row0 + r;
      const auto* w_pkts = static_cast<const device uint4*>(weights_raw) + size_t(row) * w_u4_stride;
      float acc[MAX_M] = {};
      for (uint g0 = g_begin; g0 < g_end; g0 += 8u) {
        const uint g = g0 + grp_lane;
        if (g < g_end) {
          const uint4 raw = load_cache_control<W_POLICY>(w_pkts + g * 4u + sub_lane);
          const float sc = float(scales[size_t(g) * out_dim + row]);
          const float4 w0 = float4(gr_unpack_u8_centered(raw.x)) * sc;
          const float4 w1 = float4(gr_unpack_u8_centered(raw.y)) * sc;
          const float4 w2 = float4(gr_unpack_u8_centered(raw.z)) * sc;
          const float4 w3 = float4(gr_unpack_u8_centered(raw.w)) * sc;
          const uint pkt = g * 8u + sub_lane * 2u;
          UZU_UNROLL(full)
          for (uint t = 0; t < MAX_M; ++t) {
            if (t < tok_count) {
              const size_t a_off = size_t(tok_base + t) * pkts_per_row + pkt;
              const uint4 x01 = gr_load_uint4(act, a_off);
              const uint4 x23 = gr_load_uint4(act, a_off + 1u);
              acc[t] += dot(w0, float4(as_type<bfloat4>(x01.xy))) + dot(w1, float4(as_type<bfloat4>(x01.zw))) +
                        dot(w2, float4(as_type<bfloat4>(x23.xy))) + dot(w3, float4(as_type<bfloat4>(x23.zw)));
            }
          }
        }
      }
      UZU_UNROLL(full)
      for (uint t = 0; t < MAX_M; ++t) {
        if (t < tok_count) {
          const float total = simd_sum(acc[t]);
          if (lane == 0)
            dst_tgm[t * dst_row_stride + r] = total;
        }
      }
    }
  } else {
    const uint pkt_begin = g_begin * 8u;
    const uint pkt_end = g_end * 8u;
    for (uint r = 0; r < row_count; ++r) {
      const uint row = row0 + r;
      const auto* w_pkts = static_cast<const device uint4*>(weights_raw) + size_t(row) * pkts_per_row;
      float acc[MAX_M] = {};
      for (uint pkt = pkt_begin + lane; pkt < pkt_end; pkt += METAL_SIMD_SIZE) {
        const uint4 w = load_cache_control<W_POLICY>(w_pkts + pkt);
        const float4 w0 = float4(as_type<bfloat4>(w.xy));
        const float4 w1 = float4(as_type<bfloat4>(w.zw));
        UZU_UNROLL(full)
        for (uint t = 0; t < MAX_M; ++t) {
          if (t < tok_count) {
            const uint4 x = gr_load_uint4(act, size_t(tok_base + t) * pkts_per_row + pkt);
            acc[t] += dot(w0, float4(as_type<bfloat4>(x.xy))) + dot(w1, float4(as_type<bfloat4>(x.zw)));
          }
        }
      }
      UZU_UNROLL(full)
      for (uint t = 0; t < MAX_M; ++t) {
        if (t < tok_count) {
          const float total = simd_sum(acc[t]);
          if (lane == 0)
            dst_tgm[t * dst_row_stride + r] = total;
        }
      }
    }
  }
}

// Register-resident simdgroup_half8x8 x simdgroup_half8x8 -> simdgroup_float8x8 projection for pre-M5 (Apple7-9) GPUs.
// Computes (PANELS * 8) tokens x 16 output rows directly from row-major weights with zero TGM operand staging.
template <uint PANELS, bool INT8, CachePolicy W_POLICY, typename APtr>
METAL_FUNC void gr_project_simd8(
    APtr act,
    const device void* weights_raw,
    const device bfloat* scales,
    uint tok_base,
    uint tok_count,
    uint row0,
    uint out_dim,
    uint in_dim,
    uint g_begin,
    uint g_end,
    uint lane,
    threadgroup float* dst_tgm,
    uint dst_row_stride,
    uint col_off
) {
  auto f32_elems = [](thread simdgroup_float8x8& m) -> thread float2& { return (thread float2&)m.thread_elements(); };
  auto f16_elems = [](thread simdgroup_half8x8& m) -> thread half2& { return (thread half2&)m.thread_elements(); };

  const ushort2 cell = gr_nax_cell(lane);
  const uint odd = cell.x & 1u;
  const uint pkts_per_row = in_dim / 8u;

  size_t a_row[PANELS];
  UZU_UNROLL(full)
  for (uint tp = 0; tp < PANELS; ++tp) {
    const uint ti = tok_base + min(tp * 8u + cell.x, tok_count - 1u);
    a_row[tp] = size_t(ti) * pkts_per_row;
  }

  float2 sums[2][PANELS] = {};
  for (uint g = g_begin; g < g_end; ++g) {
    float2 sc[2];
    if constexpr (INT8) {
      UZU_UNROLL(full)
      for (uint r = 0; r < 2u; ++r) {
        const uint rb = row0 + r * 8u + cell.y * 2u;
        sc[r] = float2(scales[size_t(g) * out_dim + rb], scales[size_t(g) * out_dim + rb + 1u]);
      }
    }

    float2 prods[2][PANELS] = {};
    UZU_UNROLL(full)
    for (uint s = 0; s < 2u; ++s) {
      const uint pkt_base = g * 8u + s * 4u;
      uint4 a[PANELS];
      UZU_UNROLL(full)
      for (uint tp = 0; tp < PANELS; ++tp)
        a[tp] = gr_load_uint4(act, a_row[tp] + pkt_base + cell.y);

      const uint weight_pkt = pkt_base + (cell.x >> 1);
      UZU_UNROLL(full)
      for (uint r = 0; r < 2u; ++r) {
        const uint r0 = row0 + r * 8u + cell.y * 2u;
        const uint r1 = r0 + 1u;
        half2 b0[4], b1[4];
        if constexpr (INT8) {
          const auto* w_u2 = static_cast<const device uint2*>(weights_raw);
          const uint2 raw0 = load_cache_control<W_POLICY>(w_u2 + size_t(r0) * pkts_per_row + weight_pkt);
          const uint2 raw1 = load_cache_control<W_POLICY>(w_u2 + size_t(r1) * pkts_per_row + weight_pkt);
          const half4 b0_lo = gr_unpack_u8_centered(raw0.x);
          const half4 b0_hi = gr_unpack_u8_centered(raw0.y);
          const half4 b1_lo = gr_unpack_u8_centered(raw1.x);
          const half4 b1_hi = gr_unpack_u8_centered(raw1.y);
          b0[0] = b0_lo.xy;
          b0[1] = b0_lo.zw;
          b0[2] = b0_hi.xy;
          b0[3] = b0_hi.zw;
          b1[0] = b1_lo.xy;
          b1[1] = b1_lo.zw;
          b1[2] = b1_hi.xy;
          b1[3] = b1_hi.zw;
        } else {
          const auto* w_u4 = static_cast<const device uint4*>(weights_raw);
          const uint4 raw0 = load_cache_control<W_POLICY>(w_u4 + size_t(r0) * pkts_per_row + weight_pkt);
          const uint4 raw1 = load_cache_control<W_POLICY>(w_u4 + size_t(r1) * pkts_per_row + weight_pkt);
          b0[0] = half2(as_type<bfloat2>(raw0.x));
          b0[1] = half2(as_type<bfloat2>(raw0.y));
          b0[2] = half2(as_type<bfloat2>(raw0.z));
          b0[3] = half2(as_type<bfloat2>(raw0.w));
          b1[0] = half2(as_type<bfloat2>(raw1.x));
          b1[1] = half2(as_type<bfloat2>(raw1.y));
          b1[2] = half2(as_type<bfloat2>(raw1.z));
          b1[3] = half2(as_type<bfloat2>(raw1.w));
        }

        UZU_UNROLL(full)
        for (uint tp = 0; tp < PANELS; ++tp) {
          simdgroup_half8x8 tokens, experts;
          simdgroup_float8x8 out;
          f32_elems(out) = INT8 ? prods[r][tp] : sums[r][tp];
          UZU_UNROLL(full)
          for (uint i = 0; i < 4u; ++i) {
            f16_elems(tokens) = half2(as_type<bfloat2>(a[tp][i]));
            f16_elems(experts) = half2(b0[i][odd], b1[i][odd]);
            simdgroup_multiply_accumulate(out, tokens, experts, out);
          }
          if constexpr (INT8)
            prods[r][tp] = f32_elems(out);
          else
            sums[r][tp] = f32_elems(out);
        }
      }
    }

    if constexpr (INT8) {
      UZU_UNROLL(full)
      for (uint r = 0; r < 2u; ++r) {
        UZU_UNROLL(full)
        for (uint tp = 0; tp < PANELS; ++tp)
          sums[r][tp] = fma(sc[r], prods[r][tp], sums[r][tp]);
      }
    }
  }

  UZU_UNROLL(full)
  for (uint tp = 0; tp < PANELS; ++tp) {
    const uint t_rel = tp * 8u + cell.x;
    if (t_rel < tok_count) {
      UZU_UNROLL(full)
      for (uint r = 0; r < 2u; ++r)
        *reinterpret_cast<threadgroup float2*>(dst_tgm + t_rel * dst_row_stride + col_off + r * 8u + cell.y * 2u) =
            sums[r][tp];
    }
  }
}

// Store (PANELS * 16) x (N_TILES * 16) NAX accumulator tile into TGM at column offset `col_off`.
template <uint PANELS, uint N_TILES>
METAL_FUNC void gr_store_nax_to_tgm(
    const thread F32x8 (&sums)[PANELS][N_TILES],
    uint tok_count,
    uint col_off,
    uint lane,
    threadgroup float* tgm,
    uint tgm_stride
) {
  const ushort2 cell = gr_nax_cell(lane);
  UZU_UNROLL(full)
  for (uint n = 0; n < N_TILES; ++n) {
    const uint c = col_off + n * 16u + cell.y * 4u;
    UZU_UNROLL(full)
    for (uint p = 0; p < PANELS; ++p) {
      const uint t0 = p * 16u + cell.x;
      const uint t1 = t0 + 8u;
      if (t0 < tok_count)
        *reinterpret_cast<threadgroup float4*>(tgm + t0 * tgm_stride + c) = sums[p][n].lo;
      if (t1 < tok_count)
        *reinterpret_cast<threadgroup float4*>(tgm + t1 * tgm_stride + c) = sums[p][n].hi;
    }
  }
}

// In-register 32-element Walsh-Hadamard transform (H32) directly on a NAX N_TILES=2 accumulator pair.
METAL_FUNC void gr_nax_h32(thread float4& v0, thread float4& v1, uint lane) {
  float4 a = v0 + v1;
  float4 b = v0 - v1;
  {
    const float4 ta = float4(a.x + a.y, a.x - a.y, a.z + a.w, a.z - a.w);
    const float4 tb = float4(b.x + b.y, b.x - b.y, b.z + b.w, b.z - b.w);
    a = float4(ta.x + ta.z, ta.y + ta.w, ta.x - ta.z, ta.y - ta.w);
    b = float4(tb.x + tb.z, tb.y + tb.w, tb.x - tb.z, tb.y - tb.w);
  }
  const float4 sign1 = (lane & 1u) ? -1.0f : 1.0f;
  const float4 sign8 = (lane & 8u) ? -1.0f : 1.0f;
  a = fma(sign1, a, simd_shuffle_xor(a, 1));
  b = fma(sign1, b, simd_shuffle_xor(b, 1));
  a = fma(sign8, a, simd_shuffle_xor(a, 8));
  b = fma(sign8, b, simd_shuffle_xor(b, 8));
  constexpr float inv_sqrt32 = 0.17677669529663689f;
  v0 = a * inv_sqrt32;
  v1 = b * inv_sqrt32;
}

// Native float4 32-element Walsh-Hadamard transform on 8 elements/lane across 4 consecutive lanes (zero scalar array!).
METAL_FUNC void gr_h32_vec8(thread float4& v0, thread float4& v1, uint lane) {
  {
    const float4 t0 = float4(v0.x + v0.y, v0.x - v0.y, v0.z + v0.w, v0.z - v0.w);
    const float4 t1 = float4(v1.x + v1.y, v1.x - v1.y, v1.z + v1.w, v1.z - v1.w);
    const float4 a0 = float4(t0.x + t0.z, t0.y + t0.w, t0.x - t0.z, t0.y - t0.w);
    const float4 a1 = float4(t1.x + t1.z, t1.y + t1.w, t1.x - t1.z, t1.y - t1.w);
    v0 = a0 + a1;
    v1 = a0 - a1;
  }
  {
    const float4 p0 = simd_shuffle_xor(v0, 1);
    const float4 p1 = simd_shuffle_xor(v1, 1);
    v0 = (lane & 1u) ? (p0 - v0) : (v0 + p0);
    v1 = (lane & 1u) ? (p1 - v1) : (v1 + p1);
  }
  {
    const float4 p0 = simd_shuffle_xor(v0, 2);
    const float4 p1 = simd_shuffle_xor(v1, 2);
    v0 = (lane & 2u) ? (p0 - v0) : (v0 + p0);
    v1 = (lane & 2u) ? (p1 - v1) : (v1 + p1);
  }
  constexpr float inv_sqrt32 = 0.17677669529663689f;
  v0 *= inv_sqrt32;
  v1 *= inv_sqrt32;
}

// Native float4 32-element Walsh-Hadamard transform across 8 consecutive lanes (zero scalarization!).
METAL_FUNC float4 gr_h32_vec4(float4 v, uint lane) {
  {
    const float4 t = float4(v.x + v.y, v.x - v.y, v.z + v.w, v.z - v.w);
    v = float4(t.x + t.z, t.y + t.w, t.x - t.z, t.y - t.w);
  }
  {
    const float4 p = simd_shuffle_xor(v, 1);
    v = (lane & 1u) ? (p - v) : (v + p);
  }
  {
    const float4 p = simd_shuffle_xor(v, 2);
    v = (lane & 2u) ? (p - v) : (v + p);
  }
  {
    const float4 p = simd_shuffle_xor(v, 4);
    v = (lane & 4u) ? (p - v) : (v + p);
  }
  constexpr float inv_sqrt32 = 0.17677669529663689f;
  return v * inv_sqrt32;
}

// Apply a preloaded 32-bit sign word (zero device load in hot epilogue!).
METAL_FUNC float4 gr_apply_sign_word(float4 values, uint sign_word, uint offset_in_32) {
  const uint bits = sign_word >> offset_in_32;
  return select(values, -values, (uint4(bits) & uint4(1, 2, 4, 8)) != 0);
}

// Vectorized 4-wide W_down epilogue using preloaded sign words (zero cold sign-buffer stall!).
template <bool INT8>
METAL_FUNC float4 gr_down_epilogue_f32_vec4_preloaded(
    float4 val,
    uint down_out_sign_word,
    uint up_in_sign_word,
    float inv_streams,
    uint lane
) {
  const uint c = (lane & 7u) * 4u;
  if constexpr (INT8) {
    val = gr_h32_vec4(val, lane);
    val = gr_apply_sign_word(val, down_out_sign_word, c);
  }
  const float4 scaled = val * inv_streams;
  float4 h = float4(bfloat4(float4(
      scaled.x * sigmoid(scaled.x),
      scaled.y * sigmoid(scaled.y),
      scaled.z * sigmoid(scaled.z),
      scaled.w * sigmoid(scaled.w)
  )));
  if constexpr (INT8) {
    h = gr_apply_sign_word(h, up_in_sign_word, c);
    h = gr_h32_vec4(h, lane);
  }
  return h;
}

// Store W_down epilogue output using preloaded sign words.
// When SINGLE_TOK is true, only lanes 0..7 store (1 token per SG); otherwise 4 tokens/SG (8 lanes each).
template <bool INT8, bool QUANT_I8, bool SINGLE_TOK = false, typename HiddenPtr, typename ScPtr>
METAL_FUNC void gr_store_hidden_vec4_preloaded(
    float4 val,
    uint down_out_sign_word,
    uint up_in_sign_word,
    HiddenPtr hidden,
    ScPtr hidden_scales,
    uint tok,
    uint blk,
    uint low_rank_dim,
    float inv_streams,
    uint lane
) {
  const float4 h =
      gr_down_epilogue_f32_vec4_preloaded<INT8>(val, down_out_sign_word, up_in_sign_word, inv_streams, lane);
  if constexpr (QUANT_I8) {
    gr_quant_store_g32_vec4<SINGLE_TOK>(h, hidden, hidden_scales, tok, blk, low_rank_dim / 32u, lane);
  } else if (!SINGLE_TOK || lane < 8u) {
    const uint c = (lane & 7u) * 4u;
    if constexpr (metal::is_same_v<HiddenPtr, coherent(device) device void*>) {
      *reinterpret_cast<coherent(device) device bfloat4*>(
          reinterpret_cast<coherent(device) device bfloat*>(hidden) + size_t(tok) * low_rank_dim + blk * 32u + c
      ) = bfloat4(h);
    } else {
      *reinterpret_cast<device bfloat4*>(
          reinterpret_cast<device bfloat*>(hidden) + size_t(tok) * low_rank_dim + blk * 32u + c
      ) = bfloat4(h);
    }
  }
}

// Finalize 1 H32 output block using preloaded output_rht sign word.
METAL_FUNC void gr_store_output_vec4_preloaded(
    float4 sum,
    float inv_streams,
    bool has_output_rht,
    uint output_rht_sign_word,
    device bfloat* output,
    uint tok,
    uint ch_blk,
    uint model_dim,
    uint lane
) {
  const uint c = (lane & 7u) * 4u;
  const uint ch = ch_blk * 32u + c;
  float4 out = sum * inv_streams;
  if (has_output_rht) {
    out = gr_apply_sign_word(out, output_rht_sign_word, c);
    out = gr_h32_vec4(out, lane);
  }
  *reinterpret_cast<device bfloat4*>(output + size_t(tok) * model_dim + ch) = bfloat4(out);
}

// Store W_down epilogue output (int8 + G32 scale when QUANT_I8, bfloat4 otherwise).
template <bool INT8, bool QUANT_I8, typename HiddenPtr, typename ScPtr>
METAL_FUNC void gr_store_hidden_vec4(
    float4 val,
    const device uint* down_output_signs,
    const device uint* up_input_signs,
    HiddenPtr hidden,
    ScPtr hidden_scales,
    uint tok,
    uint blk,
    uint low_rank_dim,
    float inv_streams,
    uint lane
) {
  const uint d_sign = INT8 ? down_output_signs[blk] : 0u;
  const uint u_sign = INT8 ? up_input_signs[blk] : 0u;
  gr_store_hidden_vec4_preloaded<INT8, QUANT_I8, false>(
      val,
      d_sign,
      u_sign,
      hidden,
      hidden_scales,
      tok,
      blk,
      low_rank_dim,
      inv_streams,
      lane
  );
}

// Vectorized 4-wide W_up stream epilogue (8 lanes = 1 H32 block, 4 tokens/SG in parallel!).
template <bool INT8, typename XnPtr>
METAL_FUNC float4 gr_up_stream_vec4(
    float4 val,
    const device uint* up_output_signs,
    XnPtr xn,
    uint tok,
    uint s,
    uint ch_blk,
    uint model_dim,
    uint stream_count,
    uint lane
) {
  const uint ch = ch_blk * 32u + (lane & 7u) * 4u;
  const uint flat_s = s * model_dim + ch;
  const size_t x_off = (size_t(tok) * stream_count + s) * model_dim + ch;
  bfloat4 x_bf;
  if constexpr (metal::is_same_v<XnPtr, coherent(device) device bfloat*>) {
    x_bf = *reinterpret_cast<const coherent(device) device bfloat4*>(xn + x_off);
  } else {
    x_bf = *reinterpret_cast<const device bfloat4*>(xn + x_off);
  }
  if constexpr (INT8) {
    val = gr_h32_vec4(val, lane);
    val = hadamard::apply_signs(val, up_output_signs, flat_s);
  }
  const float4 x = float4(x_bf);
  return float4(sigmoid(val.x) * x.x, sigmoid(val.y) * x.y, sigmoid(val.z) * x.z, sigmoid(val.w) * x.w);
}

// Finalize 1 H32 output block (8 lanes x float4 = 32 channels, 4 tokens/SG in parallel!).
METAL_FUNC void gr_store_output_vec4(
    float4 sum,
    float inv_streams,
    bool has_output_rht,
    const device uint* output_rht_signs,
    device bfloat* output,
    uint tok,
    uint ch_blk,
    uint model_dim,
    uint lane
) {
  const uint rht_sign = has_output_rht ? output_rht_signs[ch_blk] : 0u;
  gr_store_output_vec4_preloaded(sum, inv_streams, has_output_rht, rht_sign, output, tok, ch_blk, model_dim, lane);
}

} // namespace uzu::gated_residual
