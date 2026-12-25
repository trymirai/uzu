#include <metal_stdlib>
#include "../common/defines.h"
#include "../common/dsl.h"
#include "gated_residual_read_common.h"

using namespace metal;
using namespace uzu::gated_residual;

// Non-persistent staged Gated Residual Read kernels for prefill (batch_dim > 32) and pre-M3 GPUs.
// Uses W8A8 NAX igemm16x16x16 (132 TOPS!) on MXU GPUs for Int8H32! 100% bit-deterministic (zero float atomics).

// Repack row-major [out_dim, in_dim] weights into contiguous 16x64 NAX tiles (same byte size):
// - Int8H32: [out_dim / 16, in_dim / 64, 16, 4 uint4s] signed int8 (XOR 0x80 applied once at load time!),
//   where lane (r, cy) uint4 holds [.x = 0+cy*4, .y = 16+cy*4, .z = 32+cy*4, .w = 48+cy*4] -> 512 B contiguous bursts!
// - Bf16:    [out_dim / 16, in_dim / 64, 2 halves, 16, 4 uint4s] -> 512 B contiguous bursts!
template <GatedResidualWeightsFormat FORMAT>
VARIANTS(FORMAT, GatedResidualWeightsFormat::Bf16, GatedResidualWeightsFormat::Int8H32)
KERNEL(GatedResidualPrepareWeights)(
    const device uint* src,
    device uint4* dst,
    const constant uint& out_dim,
    const constant uint& in_dim,
    uint tile_n GROUPS(out_dim / 16),
    uint g GROUPS(in_dim / 64),
    uint tid THREADS(64)
) {
  constexpr bool INT8 = FORMAT == GatedResidualWeightsFormat::Int8H32;
  const uint num_g = in_dim / 64u;
  const uint r = tid >> 2;
  const uint cy = tid & 3u;
  const uint row = tile_n * 16u + r;

  if constexpr (INT8) {
    const uint src_words_per_row = in_dim / 4u;
    const size_t base = size_t(row) * src_words_per_row + g * 16u;
    const uint4 v = uint4(src[base + cy], src[base + 4u + cy], src[base + 8u + cy], src[base + 12u + cy]) ^ 0x80808080u;
    const size_t dst_idx = (size_t(tile_n) * num_g + g) * 64u + tid;
    dst[dst_idx] = v;
  } else {
    const auto* src4 = reinterpret_cast<const device uint4*>(src);
    const uint src_pkts_per_row = in_dim / 8u;
    UZU_UNROLL(full)
    for (uint h = 0; h < 2u; ++h) {
      const size_t dst_idx = ((size_t(tile_n) * num_g + g) * 2u + h) * 64u + tid;
      dst[dst_idx] = src4[size_t(row) * src_pkts_per_row + g * 8u + h * 4u + cy];
    }
  }
}

#define GR_INT8_MXU                                                                                                    \
  ((MATMUL == MetalMatmul::Mxu16x16x16 || MATMUL == MetalMatmul::Mxu8x16x16) &&                                        \
   FORMAT == GatedResidualWeightsFormat::Int8H32)

METAL_FUNC bfloat4
gr_rms_normed(const device bfloat* x, const device float* norm_scales, float inv_rms, float scale_offset) {
  const float4 raw = float4(*reinterpret_cast<const device bfloat4*>(x));
  const float4 sc = *reinterpret_cast<const device float4*>(norm_scales) + scale_offset;
  return bfloat4(raw * (inv_rms * sc));
}

template <MetalMatmul MATMUL, GatedResidualWeightsFormat FORMAT>
VARIANTS(MATMUL, MetalMatmul::SimdMat8x8x8, MetalMatmul::Mxu16x16x16, MetalMatmul::Mxu8x16x16)
VARIANTS(FORMAT, GatedResidualWeightsFormat::Bf16, GatedResidualWeightsFormat::Int8H32)
KERNEL(GatedResidualReadNorm)(
    device bfloat* stream,
    const device float* prev_write_gates OPTIONAL(has_pending_write),
    const device bfloat* prev_update OPTIONAL(has_pending_write),
    const constant GatedResidualReadWeights& weights,
    device bfloat* xn OPTIONAL(!GR_INT8_MXU),
    device void* xn_rot OPTIONAL(FORMAT == GatedResidualWeightsFormat::Int8H32),
    device float* xn_rot_scales OPTIONAL(GR_INT8_MXU),
    device float* row_inv_rms OPTIONAL(GR_INT8_MXU),
    device float* write_gates OPTIONAL(has_write_gate),
    const constant uint& batch_dim,
    const uint model_dim SPECIALIZE,
    const uint stream_count SPECIALIZE,
    const float norm_epsilon SPECIALIZE,
    const float norm_scale_offset SPECIALIZE,
    const bool has_pending_write SPECIALIZE,
    const bool has_write_gate SPECIALIZE,
    threadgroup float tg_w[GR_SIMDGROUPS * 8],
    uint tok GROUPS(batch_dim),
    uint lane THREADS(METAL_SIMD_SIZE),
    uint sg THREADS(GR_SIMDGROUPS)
) {
  constexpr bool INT8 = FORMAT == GatedResidualWeightsFormat::Int8H32;
  constexpr bool USE_W8A8 = gr_is_mxu(MATMUL) && INT8;
  const uint stream_dim = stream_count * model_dim;
  const uint total_k_groups = stream_dim / GR_GROUP_SIZE;

  float w_acc[8] = {};

  const size_t upd_off = size_t(tok) * model_dim;
  for (uint s = sg; s < stream_count; s += GR_SIMDGROUPS) {
    const size_t row_off = (size_t(tok) * stream_count + s) * model_dim;
    const uint scale_off = s * model_dim;
    const float prev_gate = has_pending_write ? prev_write_gates[size_t(tok) * stream_count + s] : 0.0f;

    float sq = 0.0f;
    for (uint ch = lane * 4u; ch < model_dim; ch += METAL_SIMD_SIZE * 4u) {
      float4 v = float4(*reinterpret_cast<const device bfloat4*>(stream + row_off + ch));
      if (has_pending_write) {
        const float4 upd = float4(*reinterpret_cast<const device bfloat4*>(prev_update + upd_off + ch));
        const bfloat4 updated = bfloat4(fma(prev_gate, upd, v));
        *reinterpret_cast<device bfloat4*>(stream + row_off + ch) = updated;
        v = float4(updated);
      }
      sq += dot(v, v);
    }
    const float inv_rms = rsqrt(simd_sum(sq) / float(model_dim) + norm_epsilon);
    if (USE_W8A8 && lane == 0)
      row_inv_rms[size_t(tok) * stream_count + s] = inv_rms;

    for (uint ch = lane * 4u; ch < model_dim; ch += METAL_SIMD_SIZE * 4u) {
      const bfloat4 normed =
          gr_rms_normed(stream + row_off + ch, weights.norm_scales + scale_off + ch, inv_rms, norm_scale_offset);
      if constexpr (!USE_W8A8)
        *reinterpret_cast<device bfloat4*>(xn + row_off + ch) = normed;

      if (has_write_gate) {
        const float4 fn = float4(normed);
        for (uint s_out = 0; s_out < stream_count; ++s_out) {
          const float4 w = float4(*reinterpret_cast<const device bfloat4*>(
              weights.write_weights + size_t(s_out) * stream_dim + scale_off + ch
          ));
          w_acc[s_out] += dot(w, fn);
        }
      }

      if constexpr (INT8) {
        float4 r = hadamard::apply_signs(float4(normed), weights.down_input_signs, scale_off + ch);
        hadamard::simdgroup_transform<4, 8>(ushort(lane), reinterpret_cast<thread float*>(&r));
        if constexpr (USE_W8A8) {
          const uint g = (scale_off + ch) / GR_GROUP_SIZE;
          gr_quant_store_g64_vec4(r, xn_rot, xn_rot_scales, tok, g, total_k_groups, lane);
        } else {
          *reinterpret_cast<device bfloat4*>(reinterpret_cast<device bfloat*>(xn_rot) + row_off + ch) = bfloat4(r);
        }
      }
    }
  }

  if (has_write_gate) {
    for (uint s_out = 0; s_out < stream_count; ++s_out) {
      const float sum = simd_sum(w_acc[s_out]);
      if (lane == 0)
        tg_w[sg * stream_count + s_out] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lane < stream_count) {
      const uint active_sgs = min(uint(GR_SIMDGROUPS), stream_count);
      float total = 0.0f;
      for (uint g = 0; g < active_sgs; ++g)
        total += tg_w[g * stream_count + lane];
      write_gates[size_t(tok) * stream_count + lane] = 2.0f * sigmoid(total / float(stream_count));
    }
  }
}

template <MetalMatmul MATMUL, GatedResidualWeightsFormat FORMAT, uint PANELS>
VARIANTS(MATMUL, MetalMatmul::SimdMat8x8x8, MetalMatmul::Mxu16x16x16, MetalMatmul::Mxu8x16x16)
VARIANTS(FORMAT, GatedResidualWeightsFormat::Bf16, GatedResidualWeightsFormat::Int8H32)
VARIANTS(PANELS, 2, 1)
CONSTRAINT(PANELS == 2 || (MATMUL == MetalMatmul::Mxu16x16x16 && FORMAT == GatedResidualWeightsFormat::Int8H32))
KERNEL(GatedResidualReadDown)(
    const device void* act,
    const device float* act_scales OPTIONAL(GR_INT8_MXU),
    const constant GatedResidualReadWeights& weights,
    device void* hidden,
    device float* hidden_scales OPTIONAL(GR_INT8_MXU),
    const constant uint& batch_dim,
    const uint model_dim SPECIALIZE,
    const uint stream_count SPECIALIZE,
    const uint low_rank_dim SPECIALIZE,
    const bool large_batch SPECIALIZE,
    threadgroup float tgm[GR_SIMDGROUPS * 32 * 32],
    uint m_tile GROUPS(if large_batch { batch_dim.div_ceil(PANELS * 32) } else { batch_dim.div_ceil(16) }),
    uint blk GROUPS(if large_batch { low_rank_dim / 64 } else { low_rank_dim / 32 }),
    uint lane THREADS(METAL_SIMD_SIZE),
    uint sg THREADS(GR_SIMDGROUPS)
) {
  constexpr bool INT8 = FORMAT == GatedResidualWeightsFormat::Int8H32;
  constexpr bool USE_NAX = gr_is_mxu(MATMUL);
  constexpr bool NARROW_M6 = MATMUL == MetalMatmul::Mxu8x16x16;
  constexpr bool USE_W8A8 = USE_NAX && INT8;

  const uint stream_dim = stream_count * model_dim;
  const uint total_k_groups = stream_dim / GR_GROUP_SIZE;
  const float inv_streams = 1.0f / float(stream_count);
  const uint sub_tok = lane >> 3;
  const uint c = (lane & 7u) * 4u;

  if (!large_batch) {
    // 16-token tile with 2 K-halves x 2 row-halves (4 SGs) -> 32 TGs at b=64, 128 TGs at b=256!
    const uint k_half = sg >> 1;
    const uint n_half = sg & 1u;
    const uint tok_base = m_tile * 16u;
    if (tok_base >= batch_dim)
      return;
    const uint tok_count = min(16u, batch_dim - tok_base);
    const uint row0 = blk * 32u + n_half * 16u;
    const uint g0 = (k_half * total_k_groups) / 2u;
    const uint g1 = ((k_half + 1u) * total_k_groups) / 2u;
    threadgroup float* k_tgm = tgm + k_half * (16u * 32u);

    if constexpr (USE_NAX) {
      F32x8 sums[1][1];
      if constexpr (USE_W8A8) {
        gr_project_nax_i8<1, 1, CachePolicy::BypassL1, false, false, true, NARROW_M6>(
            act,
            act_scales,
            weights.down_weights,
            weights.down_scales,
            tok_base,
            batch_dim,
            row0,
            low_rank_dim,
            stream_dim,
            g0,
            g1,
            lane,
            sums
        );
      } else {
        gr_project_nax_bf16<1, 1, CachePolicy::BypassL1>(
            act,
            weights.down_weights,
            tok_base,
            batch_dim,
            row0,
            stream_dim,
            g0,
            g1,
            lane,
            sums
        );
      }
      gr_store_nax_to_tgm<1, 1>(sums, tok_count, n_half * 16u, lane, k_tgm, 32u);
    } else if (tok_count <= 2u) {
      gr_project_rows_simd<2, INT8, CachePolicy::BypassL1>(
          act,
          weights.down_weights,
          weights.down_scales,
          tok_base,
          tok_count,
          row0,
          16u,
          low_rank_dim,
          stream_dim,
          g0,
          g1,
          lane,
          k_tgm + n_half * 16u,
          32u
      );
    } else {
      gr_project_simd8<2, INT8, CachePolicy::BypassL1>(
          act,
          weights.down_weights,
          weights.down_scales,
          tok_base,
          tok_count,
          row0,
          low_rank_dim,
          stream_dim,
          g0,
          g1,
          lane,
          k_tgm,
          32u,
          n_half * 16u
      );
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint t = sg * 4u + sub_tok;
    if (t < tok_count) {
      const float4 val = *reinterpret_cast<const threadgroup float4*>(tgm + (0u * 16u + t) * 32u + c) +
                         *reinterpret_cast<const threadgroup float4*>(tgm + (1u * 16u + t) * 32u + c);
      gr_store_hidden_vec4<INT8, USE_W8A8>(
          val,
          weights.down_output_signs,
          weights.up_input_signs,
          hidden,
          hidden_scales,
          tok_base + t,
          blk,
          low_rank_dim,
          inv_streams,
          lane
      );
    }
    return;
  }

  const uint tok_base = m_tile * PANELS * 32u + sg / 2u * (PANELS * 16u);
  if (tok_base >= batch_dim)
    return;
  const uint tok_count = min(PANELS * 16u, batch_dim - tok_base);
  const uint row_blk = blk * 2u + sg % 2u;
  const uint row0 = row_blk * 32u;
  threadgroup float* sg_tgm = tgm + sg * (32u * 32u);

  if constexpr (USE_NAX) {
    F32x8 sums[PANELS][2];
    if constexpr (USE_W8A8) {
      gr_project_nax_i8<PANELS, 2, CachePolicy::Cached, false, false, false, NARROW_M6>(
          act,
          act_scales,
          weights.down_weights,
          weights.down_scales,
          tok_base,
          batch_dim,
          row0,
          low_rank_dim,
          stream_dim,
          0u,
          total_k_groups,
          lane,
          sums
      );
    } else {
      gr_project_nax_bf16<PANELS, 2, CachePolicy::BypassL1>(
          act,
          weights.down_weights,
          tok_base,
          batch_dim,
          row0,
          stream_dim,
          0u,
          total_k_groups,
          lane,
          sums
      );
    }
    const ushort2 cell = gr_nax_cell(lane);
    const uint col0 = row0 + cell.y * 4u;
    const uint col1 = col0 + 16u;
    const uint down_blocks = low_rank_dim / 32u;
    const uint num_g = down_blocks >> 1;
    const uint g = row_blk >> 1;
    const uint blk_odd = row_blk & 1u;

    auto finish_pair = [&](float4 v0, float4 v1, uint t) {
      if constexpr (INT8) {
        gr_nax_h32(v0, v1, lane);
        v0 = hadamard::apply_signs(v0, weights.down_output_signs, col0);
        v1 = hadamard::apply_signs(v1, weights.down_output_signs, col1);
      }
      const float4 s0 = v0 * inv_streams;
      const float4 s1 = v1 * inv_streams;
      float4 h0 = float4(
          bfloat4(float4(s0.x * sigmoid(s0.x), s0.y * sigmoid(s0.y), s0.z * sigmoid(s0.z), s0.w * sigmoid(s0.w)))
      );
      float4 h1 = float4(
          bfloat4(float4(s1.x * sigmoid(s1.x), s1.y * sigmoid(s1.y), s1.z * sigmoid(s1.z), s1.w * sigmoid(s1.w)))
      );
      if constexpr (INT8) {
        h0 = hadamard::apply_signs(h0, weights.up_input_signs, col0);
        h1 = hadamard::apply_signs(h1, weights.up_input_signs, col1);
        gr_nax_h32(h0, h1, lane);
      }
      if constexpr (USE_W8A8) {
        float amax =
            max(max(max(abs(h0.x), abs(h0.y)), max(abs(h0.z), abs(h0.w))),
                max(max(abs(h1.x), abs(h1.y)), max(abs(h1.z), abs(h1.w))));
        amax = max(amax, simd_shuffle_xor(amax, 1));
        amax = max(amax, simd_shuffle_xor(amax, 8));
        const float scale = amax > 0.0f ? (amax / 127.0f) : 0.0f;
        const float inv_scale = amax > 0.0f ? (127.0f / amax) : 0.0f;
        if (t < tok_count) {
          const uint tok = tok_base + t;
          const uint q0 = as_type<uint>(char4(rint(clamp(h0 * inv_scale, -127.0f, 127.0f))));
          const uint q1 = as_type<uint>(char4(rint(clamp(h1 * inv_scale, -127.0f, 127.0f))));
          const size_t pair_idx = ((size_t(tok) * num_g + g) * 4u + cell.y) * 2u + blk_odd;
          gr_store_uint2(hidden, pair_idx, uint2(q0, q1));
          if (cell.y == 0u)
            hidden_scales[size_t(tok) * down_blocks + row_blk] = scale;
        }
      } else {
        if (t < tok_count) {
          const size_t base = size_t(tok_base + t) * low_rank_dim;
          *reinterpret_cast<device bfloat4*>(reinterpret_cast<device bfloat*>(hidden) + base + col0) = bfloat4(h0);
          *reinterpret_cast<device bfloat4*>(reinterpret_cast<device bfloat*>(hidden) + base + col1) = bfloat4(h1);
        }
      }
    };
    UZU_UNROLL(full)
    for (uint p = 0; p < PANELS; ++p) {
      finish_pair(sums[p][0].lo, sums[p][1].lo, p * 16u + cell.x);
      finish_pair(sums[p][0].hi, sums[p][1].hi, p * 16u + cell.x + 8u);
    }
    return;
  }

  for (uint t0 = 0; t0 < tok_count; t0 += 16u) {
    const uint tc = min(16u, tok_count - t0);
    for (uint r_half = 0; r_half < 2u; ++r_half) {
      gr_project_simd8<2, INT8, CachePolicy::BypassL1>(
          act,
          weights.down_weights,
          weights.down_scales,
          tok_base + t0,
          tc,
          row0 + r_half * 16u,
          low_rank_dim,
          stream_dim,
          0u,
          total_k_groups,
          lane,
          sg_tgm + t0 * 32u,
          32u,
          r_half * 16u
      );
    }
  }

  simdgroup_barrier(mem_flags::mem_threadgroup);

  for (uint t = sub_tok; t < tok_count; t += 4u) {
    const float4 val = *reinterpret_cast<const threadgroup float4*>(sg_tgm + t * 32u + c);
    gr_store_hidden_vec4<INT8, false>(
        val,
        weights.down_output_signs,
        weights.up_input_signs,
        hidden,
        hidden_scales,
        tok_base + t,
        row_blk,
        low_rank_dim,
        inv_streams,
        lane
    );
  }
}

template <MetalMatmul MATMUL, GatedResidualWeightsFormat FORMAT>
VARIANTS(MATMUL, MetalMatmul::SimdMat8x8x8, MetalMatmul::Mxu16x16x16, MetalMatmul::Mxu8x16x16)
VARIANTS(FORMAT, GatedResidualWeightsFormat::Bf16, GatedResidualWeightsFormat::Int8H32)
KERNEL(GatedResidualReadUp)(
    const device void* hidden,
    const device float* hidden_scales OPTIONAL(GR_INT8_MXU),
    const device bfloat* xn OPTIONAL(!GR_INT8_MXU),
    const device bfloat* stream OPTIONAL(GR_INT8_MXU),
    const device float* row_inv_rms OPTIONAL(GR_INT8_MXU),
    const constant GatedResidualReadWeights& weights,
    device bfloat* output,
    const constant uint& batch_dim,
    const uint model_dim SPECIALIZE,
    const uint stream_count SPECIALIZE,
    const uint low_rank_dim SPECIALIZE,
    const float norm_scale_offset SPECIALIZE,
    const bool has_output_rht SPECIALIZE,
    threadgroup float tgm[GR_SIMDGROUPS * 32 * 32],
    threadgroup float accum[32 * 32],
    uint m_tile GROUPS(batch_dim.div_ceil(32)),
    uint ch_blk GROUPS(model_dim / 32),
    uint lane THREADS(METAL_SIMD_SIZE),
    uint sg THREADS(GR_SIMDGROUPS)
) {
  constexpr bool INT8 = FORMAT == GatedResidualWeightsFormat::Int8H32;
  constexpr bool USE_NAX = gr_is_mxu(MATMUL);
  constexpr bool NARROW_M6 = MATMUL == MetalMatmul::Mxu8x16x16;
  constexpr bool USE_W8A8 = USE_NAX && INT8;

  const uint stream_dim = stream_count * model_dim;
  const uint up_k_groups = low_rank_dim / GR_GROUP_SIZE;
  const uint tok_base = m_tile * 32u;
  const uint tok_count = min(32u, batch_dim - tok_base);
  const float inv_streams = 1.0f / float(stream_count);
  const uint sub_tok = lane >> 3;
  const uint c = (lane & 7u) * 4u;
  const uint sub_tok_tg = sg * 4u + sub_tok;

  for (uint t = sub_tok_tg; t < tok_count; t += 16u)
    *reinterpret_cast<threadgroup float4*>(accum + t * 32u + c) = float4(0.0f);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint s_base = 0; s_base < stream_count; s_base += GR_SIMDGROUPS) {
    const uint s = s_base + sg;
    threadgroup float* s_tgm = tgm + sg * (32u * 32u);
    if (s < stream_count) {
      const uint row0 = s * model_dim + ch_blk * 32u;
      if constexpr (USE_NAX) {
        F32x8 sums[2][2];
        if constexpr (USE_W8A8) {
          gr_project_nax_i8<2, 2, CachePolicy::BypassL1, true, false, false, NARROW_M6>(
              hidden,
              hidden_scales,
              weights.up_weights,
              weights.up_scales,
              tok_base,
              batch_dim,
              row0,
              stream_dim,
              low_rank_dim,
              0u,
              up_k_groups,
              lane,
              sums
          );
        } else {
          gr_project_nax_bf16<2, 2, CachePolicy::BypassL1>(
              hidden,
              weights.up_weights,
              tok_base,
              batch_dim,
              row0,
              low_rank_dim,
              0u,
              up_k_groups,
              lane,
              sums
          );
        }
        const ushort2 cell = gr_nax_cell(lane);
        const uint c0 = cell.y * 4u;
        const uint c1 = 16u + c0;
        auto finish_row = [&](float4 v0, float4 v1, uint t) {
          if constexpr (INT8) {
            gr_nax_h32(v0, v1, lane);
            v0 = hadamard::apply_signs(v0, weights.up_output_signs, row0 + c0);
            v1 = hadamard::apply_signs(v1, weights.up_output_signs, row0 + c1);
          }
          if (t < tok_count) {
            const size_t x_base = (size_t(tok_base + t) * stream_count + s) * model_dim + ch_blk * 32u;
            float4 x0, x1;
            if constexpr (USE_W8A8) {
              const float inv_rms = row_inv_rms[size_t(tok_base + t) * stream_count + s];
              const device float* norm_scales = weights.norm_scales + s * model_dim + ch_blk * 32u;
              x0 = float4(gr_rms_normed(stream + x_base + c0, norm_scales + c0, inv_rms, norm_scale_offset));
              x1 = float4(gr_rms_normed(stream + x_base + c1, norm_scales + c1, inv_rms, norm_scale_offset));
            } else {
              x0 = float4(*reinterpret_cast<const device bfloat4*>(xn + x_base + c0));
              x1 = float4(*reinterpret_cast<const device bfloat4*>(xn + x_base + c1));
            }
            *reinterpret_cast<threadgroup float4*>(s_tgm + t * 32u + c0) =
                float4(sigmoid(v0.x) * x0.x, sigmoid(v0.y) * x0.y, sigmoid(v0.z) * x0.z, sigmoid(v0.w) * x0.w);
            *reinterpret_cast<threadgroup float4*>(s_tgm + t * 32u + c1) =
                float4(sigmoid(v1.x) * x1.x, sigmoid(v1.y) * x1.y, sigmoid(v1.z) * x1.z, sigmoid(v1.w) * x1.w);
          }
        };
        UZU_UNROLL(full)
        for (uint p = 0; p < 2u; ++p) {
          finish_row(sums[p][0].lo, sums[p][1].lo, p * 16u + cell.x);
          finish_row(sums[p][0].hi, sums[p][1].hi, p * 16u + cell.x + 8u);
        }
      } else {
        for (uint t0 = 0; t0 < tok_count; t0 += 16u) {
          const uint tc = min(16u, tok_count - t0);
          if (tc <= 2u) {
            gr_project_rows_simd<2, INT8, CachePolicy::BypassL1>(
                hidden,
                weights.up_weights,
                weights.up_scales,
                tok_base + t0,
                tc,
                row0,
                32u,
                stream_dim,
                low_rank_dim,
                0u,
                up_k_groups,
                lane,
                s_tgm + t0 * 32u,
                32u
            );
          } else {
            for (uint r_half = 0; r_half < 2u; ++r_half) {
              gr_project_simd8<2, INT8, CachePolicy::BypassL1>(
                  hidden,
                  weights.up_weights,
                  weights.up_scales,
                  tok_base + t0,
                  tc,
                  row0 + r_half * 16u,
                  stream_dim,
                  low_rank_dim,
                  0u,
                  up_k_groups,
                  lane,
                  s_tgm + t0 * 32u,
                  32u,
                  r_half * 16u
              );
            }
          }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint t = sub_tok; t < tok_count; t += 4u) {
          const float4 v = *reinterpret_cast<const threadgroup float4*>(s_tgm + t * 32u + c);
          *reinterpret_cast<threadgroup float4*>(s_tgm + t * 32u + c) = gr_up_stream_vec4<
              INT8>(v, weights.up_output_signs, xn, tok_base + t, s, ch_blk, model_dim, stream_count, lane);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint active = min(uint(GR_SIMDGROUPS), stream_count - s_base);
    for (uint t = sub_tok_tg; t < tok_count; t += 16u) {
      float4 sum = *reinterpret_cast<const threadgroup float4*>(accum + t * 32u + c);
      for (uint a = 0; a < active; ++a)
        sum += *reinterpret_cast<const threadgroup float4*>(tgm + (a * 32u + t) * 32u + c);
      *reinterpret_cast<threadgroup float4*>(accum + t * 32u + c) = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  for (uint t = sub_tok_tg; t < tok_count; t += 16u) {
    const float4 sum = *reinterpret_cast<const threadgroup float4*>(accum + t * 32u + c);
    gr_store_output_vec4(
        sum,
        inv_streams,
        has_output_rht,
        weights.output_rht_signs,
        output,
        tok_base + t,
        ch_blk,
        model_dim,
        lane
    );
  }
}
