#include <metal_stdlib>
#include "../common/defines.h"
#include "../common/dsl.h"
#include "../common/packed_simd8.h"
#include "gated_residual_read_common.h"

using namespace metal;
using namespace uzu::gated_residual;

#define GR_SIMDGROUPS 4

// Pre-M3 and large batches use separate dispatches. MXU weights are
// contiguous 16x64 tiles with the INT8 sign bit flipped during packing.
// SIMD8 weights use the shared lane layout in packed_simd8.h.
template <GatedResidualWeightsFormat FORMAT>
VARIANTS(FORMAT, GatedResidualWeightsFormat::Bf16, GatedResidualWeightsFormat::Int8H32)
KERNEL(GatedResidualPrepareWeights)(
    const device uint* src,
    device uint4* dst,
    const bool packed_simd8 SPECIALIZE,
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
    if (packed_simd8) {
      uzu::packed_simd8::pack<8>(src, reinterpret_cast<device uint*>(dst), in_dim, tile_n * 2 + tid / 32, g, tid % 32);
      return;
    }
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

template <MetalMatmul MATMUL, GatedResidualWeightsFormat FORMAT, uint SG>
VARIANTS(MATMUL, MetalMatmul::SimdMat8x8x8, MetalMatmul::Mxu16x16x16, MetalMatmul::Mxu8x16x16)
VARIANTS(FORMAT, GatedResidualWeightsFormat::Bf16, GatedResidualWeightsFormat::Int8H32)
VARIANTS(SG, 4, 16)
CONSTRAINT(SG == 4 || (MATMUL == MetalMatmul::SimdMat8x8x8 && FORMAT == GatedResidualWeightsFormat::Int8H32))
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
    threadgroup float tg_sq[SG],
    threadgroup float tg_w[SG * 8],
    uint row GROUPS(if SG == 16 { batch_dim * stream_count } else { batch_dim }),
    uint lane THREADS(METAL_SIMD_SIZE),
    uint sg THREADS(SG)
) {
  constexpr bool INT8 = FORMAT == GatedResidualWeightsFormat::Int8H32;
  constexpr bool USE_W8A8 = is_mxu(MATMUL) && INT8;

  // Packed SIMD8 assigns the whole threadgroup to one stream. Otherwise
  // each SIMD group normalizes its own stream of the same token.
  constexpr bool PACKED = SG == 16;
  const uint tok = PACKED ? row / stream_count : row;
  const uint first_stream = PACKED ? row % stream_count : sg;
  GrStream input{
      stream,
      prev_write_gates,
      prev_update,
      has_pending_write,
      &weights,
      model_dim,
      stream_count,
      norm_epsilon,
      norm_scale_offset
  };
  GrWrite write{has_write_gate ? stream_count : 0u};
  for (uint s = first_stream; s < stream_count; s += SG) {
    float inv = input.normalize<PACKED ? SG : 1, INT8, USE_W8A8>(
        tok,
        s,
        PACKED ? sg : 0,
        lane,
        tg_sq,
        USE_W8A8 ? nullptr : xn,
        xn_rot,
        xn_rot_scales,
        &write
    );
    if (USE_W8A8 && lane == 0)
      row_inv_rms[size_t(tok) * stream_count + s] = inv;
  }

  if (has_write_gate)
    write.store<SG, PACKED>(write_gates + size_t(row) * stream_count, tg_w, stream_count, sg, lane);
}

// Each input panel spans 16 tokens. Each output tile spans 16 channels.
// A BF16 group occupies two consecutive MXU packets.
template <bool INT8, bool UP, bool FUSED, uint PANELS, uint TILES>
METAL_FUNC void gr_project_mxu(
    GrMatrix mat,
    const device void* input,
    const device float* scales,
    uint tok_base,
    uint batch_dim,
    uint row,
    uint begin,
    uint end,
    uint lane,
    thread F32x8 (&sums)[PANELS][TILES]
) {
  constexpr uint PACKETS = INT8 ? 1u : 2u;
  constexpr CachePolicy POLICY = INT8 && !UP && TILES == 2 ? CachePolicy::Cached : CachePolicy::BypassL1;
  const auto cell = lane_cell(lane);
  const uint groups = (mat.in_dim / GR_GROUP_SIZE) * PACKETS;
  const auto data = static_cast<const device uint4*>(input);
  uint2 rows[PANELS];
  UZU_UNROLL(full)
  for (uint p = 0; p < PANELS; ++p) {
    uint t = tok_base + p * 16u + cell.x;
    rows[p] = min(uint2(t, t + 8u), batch_dim - 1u) * groups;
  }

  auto project = [&](uint g) {
    MxuTile weights[TILES];
    UZU_UNROLL(full)
    for (uint n = 0; n < TILES; ++n)
      weights[n] = mat.tile<INT8, POLICY>(row + n * 16u, g, cell);

    // Issue the panel reads together so the second panel can load while the first is consumed.
    MxuInput x[PANELS];
    UZU_UNROLL(full)
    for (uint p = 0; p < PANELS; ++p) {
      const uint2 idx = rows[p] + g;
      x[p] = gr_mxu_input<INT8, false>(data, scales, UP, idx.x, idx.y, cell.y);
    }
    UZU_UNROLL(full)
    for (uint p = 0; p < PANELS; ++p) {
      UZU_UNROLL(full)
      for (uint n = 0; n < TILES; ++n)
        gr_mxu_mma<INT8, false, FUSED>(UP, x[p], weights[n], sums[p][n]);
    }
  };
  if constexpr (TILES == 1) {
    UZU_UNROLL(2)
    for (uint g = begin * PACKETS; g < end * PACKETS; ++g)
      project(g);
  } else {
    for (uint g = begin * PACKETS; g < end * PACKETS; ++g)
      project(g);
  }
}

template <MetalMatmul MATMUL, GatedResidualWeightsFormat FORMAT, uint PANELS>
VARIANTS(MATMUL, MetalMatmul::SimdMat8x8x8, MetalMatmul::Mxu16x16x16, MetalMatmul::Mxu8x16x16)
VARIANTS(FORMAT, GatedResidualWeightsFormat::Bf16, GatedResidualWeightsFormat::Int8H32)
VARIANTS(PANELS, 2, 1)
CONSTRAINT(PANELS == 2 || ((MATMUL == MetalMatmul::Mxu16x16x16 || MATMUL == MetalMatmul::SimdMat8x8x8) &&
                           FORMAT == GatedResidualWeightsFormat::Int8H32))
KERNEL(GatedResidualReadDown)(
    const device void* act,
    const device float* act_scales OPTIONAL(GR_INT8_MXU),
    const constant GatedResidualReadWeights& weights,
    device void* hidden,
    device float* hidden_scales OPTIONAL(GR_INT8_MXU),
    const constant uint& batch_dim,
    const constant uint& splits,
    const uint model_dim SPECIALIZE,
    const uint stream_count SPECIALIZE,
    const uint low_rank_dim SPECIALIZE,
    const bool large_batch SPECIALIZE,
    threadgroup float tgm[GR_SIMDGROUPS * 32 * 32],
    uint split GROUPS(splits),
    uint blk GROUPS(if large_batch { low_rank_dim / 64 } else { low_rank_dim / 32 }),
    uint m_tile GROUPS(if large_batch { batch_dim.div_ceil(PANELS * 32) } else { batch_dim.div_ceil(PANELS * 8) }),
    uint lane THREADS(METAL_SIMD_SIZE),
    uint sg THREADS(GR_SIMDGROUPS)
) {
  constexpr bool INT8 = FORMAT == GatedResidualWeightsFormat::Int8H32;
  constexpr bool MXU = is_mxu(MATMUL);
  constexpr bool FUSED = MATMUL == MetalMatmul::Mxu8x16x16;
  constexpr bool USE_W8A8 = MXU && INT8;

  const uint stream_dim = stream_count * model_dim;
  const uint total_k_groups = stream_dim / GR_GROUP_SIZE;
  const float inv_streams = 1.0f / float(stream_count);
  const uint sub_tok = lane >> 3;
  const uint c = (lane & 7u) * 4u;

  if constexpr (!MXU && PANELS == 1) {
    // Each group writes one K split for eight tokens and one H32 block.
    // The following reduction dispatch owns the epilogue.
    const ushort2 cell = lane_cell(lane);
    const uint tok = m_tile * 8 + cell.x;
    const uint groups = total_k_groups / splits;
    const float2 sum = uzu::packed_simd8::project<8>(
        static_cast<const device uint4*>(act) + min(tok, batch_dim - 1) * (stream_dim / 8),
        weights.down_weights,
        weights.down_scales,
        nullptr,
        blk * 32 + sg * 8,
        stream_dim,
        low_rank_dim,
        split * groups,
        (split + 1) * groups,
        lane
    );
    if (tok < batch_dim) {
      auto partials = static_cast<device float*>(hidden);
      auto dst = partials + ((blk * batch_dim + tok) * splits + split) * 32 + sg * 8 + cell.y * 2;
      *reinterpret_cast<device float2*>(dst) = sum;
    }
    return;
  }

  const GrMatrix down{weights.down_weights, weights.down_scales, stream_dim, low_rank_dim};
  auto finish_hidden = [&](auto sum, uint token, uint ch) {
    gr_store_hidden<INT8, USE_W8A8>(sum, weights, hidden, hidden_scales, token, ch, low_rank_dim, inv_streams, lane);
  };
  if (!large_batch) {
    // Two K splits and two output tiles share a threadgroup.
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

    if constexpr (MXU) {
      F32x8 sums[1][1] = {};
      gr_project_mxu<INT8, false, FUSED>(down, act, act_scales, tok_base, batch_dim, row0, g0, g1, lane, sums);
      const auto cell = lane_cell(lane);
      auto dst = reinterpret_cast<threadgroup float4*>(k_tgm + n_half * 16 + cell.y * 4);
      if (cell.x < tok_count)
        dst[cell.x * 8] = sums[0][0].lo;
      if (cell.x + 8 < tok_count)
        dst[(cell.x + 8) * 8] = sums[0][0].hi;
    } else {
      gr_project_simd<INT8, 2, 1>(
          down,
          static_cast<const device uint4*>(act),
          tok_base,
          tok_count,
          row0,
          g0,
          g1,
          lane,
          k_tgm + n_half * 16
      );
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint t = sg * 4u + sub_tok;
    if (t < tok_count) {
      const float4 val = *reinterpret_cast<const threadgroup float4*>(tgm + (0u * 16u + t) * 32u + c) +
                         *reinterpret_cast<const threadgroup float4*>(tgm + (1u * 16u + t) * 32u + c);
      finish_hidden(val, tok_base + t, blk * 32 + c);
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

  if constexpr (MXU) {
    F32x8 sums[PANELS][2] = {};
    gr_project_mxu<INT8, false, FUSED>(down, act, act_scales, tok_base, batch_dim, row0, 0, total_k_groups, lane, sums);
    const ushort2 cell = lane_cell(lane);
    const uint col0 = row0 + cell.y * 4u;
    auto finish_pair = [&](float4 v0, float4 v1, uint t) {
      if (t < tok_count)
        finish_hidden(F32x8(v0, v1), tok_base + t, col0);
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
    gr_project_simd<INT8, 2, 2>(
        down,
        static_cast<const device uint4*>(act),
        tok_base + t0,
        tc,
        row0,
        0,
        total_k_groups,
        lane,
        sg_tgm + t0 * 32
    );
  }

  simdgroup_barrier(mem_flags::mem_threadgroup);

  for (uint t = sub_tok; t < tok_count; t += 4u) {
    const float4 val = *reinterpret_cast<const threadgroup float4*>(sg_tgm + t * 32u + c);
    finish_hidden(val, tok_base + t, row0 + c);
  }
}

KERNEL(GatedResidualReadReduce)(
    const device float* partials,
    const device float* write_partials OPTIONAL(has_write_gate),
    const constant GatedResidualReadWeights& weights,
    device half* hidden,
    device float* write_gates OPTIONAL(has_write_gate),
    const constant uint& batch_dim,
    const constant uint& splits,
    const uint low_rank_dim SPECIALIZE,
    const bool has_write_gate SPECIALIZE,
    uint tok GROUPS(batch_dim),
    uint blk GROUPS(low_rank_dim / 32),
    uint lane THREADS(32)
) {
  // Each lane sums one channel across all K splits and keeps it for the H32 transforms.
  const auto src = partials + (blk * batch_dim + tok) * splits * 32;
  float v = 0;
  UZU_UNROLL(16)
  for (uint i = 0; i < splits; ++i)
    v += src[i * 32 + lane];
  const uint ch = blk * 32 + lane;
  const float h = gr_hidden<true>(v, weights, ch, 0.25f, lane);
  hidden[tok * low_rank_dim + ch] = half(bfloat(h));
  if (has_write_gate && blk == 0 && lane < 4) {
    float value = 0;
    for (uint stream = 0; stream < 4; ++stream)
      value += write_partials[(tok * 4 + stream) * 4 + lane];
    write_gates[tok * 4 + lane] = GrWrite::gate(value, 4);
  }
}

template <MetalMatmul MATMUL, GatedResidualWeightsFormat FORMAT, uint SG>
VARIANTS(MATMUL, MetalMatmul::SimdMat8x8x8, MetalMatmul::Mxu16x16x16, MetalMatmul::Mxu8x16x16)
VARIANTS(FORMAT, GatedResidualWeightsFormat::Bf16, GatedResidualWeightsFormat::Int8H32)
VARIANTS(SG, 4, 16)
CONSTRAINT(SG == 4 || (MATMUL == MetalMatmul::SimdMat8x8x8 && FORMAT == GatedResidualWeightsFormat::Int8H32))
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
    threadgroup float* tgm THREADGROUP(if SG == 16 { 4 * 8 * 32 } else { 4 * 32 * 32 }),
    uint m_tile GROUPS(if SG == 16 { batch_dim.div_ceil(8) } else { batch_dim.div_ceil(32) }),
    uint ch_blk GROUPS(model_dim / 32),
    uint lane THREADS(METAL_SIMD_SIZE),
    uint sg THREADS(SG)
) {
  constexpr bool INT8 = FORMAT == GatedResidualWeightsFormat::Int8H32;
  constexpr bool MXU = is_mxu(MATMUL);
  constexpr bool FUSED = MATMUL == MetalMatmul::Mxu8x16x16;
  const uint stream_dim = stream_count * model_dim;
  const GrMatrix up{weights.up_weights, weights.up_scales, low_rank_dim, stream_dim};
  const uint up_k_groups = low_rank_dim / GR_GROUP_SIZE;
  const float inv_streams = 1.0f / float(stream_count);
  if constexpr (SG == 16) {
    const ushort2 cell = lane_cell(lane);
    const uint s = sg / 4;
    const uint tok = min(m_tile * 8 + cell.x, batch_dim - 1);
    const uint row = s * model_dim + ch_blk * 32 + (sg % 4) * 8;
    const float2 sum = uzu::packed_simd8::project<8>(
        static_cast<const device uint4*>(hidden) + tok * (low_rank_dim / 8),
        weights.up_weights,
        weights.up_scales,
        nullptr,
        row,
        low_rank_dim,
        stream_dim,
        0,
        up_k_groups,
        lane
    );
    auto dst = tgm + (s * 8 + cell.x) * 32 + (sg % 4) * 8 + cell.y * 2;
    *reinterpret_cast<threadgroup float2*>(dst) = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint t = m_tile * 8 + sg;
    if (sg < 8 && t < batch_dim) {
      const float4 proj = *reinterpret_cast<threadgroup float4*>(tgm + ((lane / 8) * 8 + sg) * 32 + (lane % 8) * 4);
      float4 sum = gr_up_stream_vec4<true>(proj, weights.up_output_signs, xn, t, lane / 8, ch_blk, model_dim, 4, lane);
      sum += simd_shuffle_xor(sum, 8);
      sum += simd_shuffle_xor(sum, 16);
      if (lane < 8)
        gr_store_output_vec4(
            sum,
            inv_streams,
            has_output_rht,
            weights.output_rht_signs,
            output,
            t,
            ch_blk,
            model_dim,
            lane
        );
    }
    return;
  }

  const uint tok_base = m_tile * 32u;
  const uint tok_count = min(32u, batch_dim - tok_base);
  const uint sub_tok = lane >> 3;
  const uint c = (lane & 7u) * 4u;
  const uint sub_tok_tg = sg * 4u + sub_tok;

  // Each thread reduces the same two token fragments across all streams.
  float4 accum[2] = {};
  for (uint s_base = 0; s_base < stream_count; s_base += GR_SIMDGROUPS) {
    const uint s = s_base + sg;
    threadgroup float* s_tgm = tgm + sg * (32u * 32u);
    if (s < stream_count) {
      const uint row0 = s * model_dim + ch_blk * 32u;
      if constexpr (MXU) {
        F32x8 sums[2][2] = {};
        gr_project_mxu<INT8, true, FUSED>(
            up,
            hidden,
            hidden_scales,
            tok_base,
            batch_dim,
            row0,
            0,
            up_k_groups,
            lane,
            sums
        );
        const ushort2 cell = lane_cell(lane);
        const uint c0 = cell.y * 4u;
        const uint c1 = 16u + c0;
        auto finish_row = [&](float4 v0, float4 v1, uint t) {
          if constexpr (INT8) {
            const auto v = gr_h32(F32x8(v0, v1), lane);
            v0 = hadamard::apply_signs(v.lo, weights.up_output_signs, row0 + c0);
            v1 = hadamard::apply_signs(v.hi, weights.up_output_signs, row0 + c1);
          }
          if (t < tok_count) {
            const size_t x_base = (size_t(tok_base + t) * stream_count + s) * model_dim + ch_blk * 32u;
            auto gate = [&](float4 v, uint col) {
              float4 x;
              if constexpr (INT8) {
                const float inv = row_inv_rms[size_t(tok_base + t) * stream_count + s];
                x = float4(
                    gr_rms_normed(stream + x_base + col, weights.norm_scales + row0 + col, inv, norm_scale_offset)
                );
              } else {
                x = float4(*reinterpret_cast<const device bfloat4*>(xn + x_base + col));
              }
              *reinterpret_cast<threadgroup float4*>(s_tgm + t * 32u + col) = gr_sigmoid(v) * x;
            };
            gate(v0, c0);
            gate(v1, c1);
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
          gr_project_simd<INT8, 2, 2>(
              up,
              static_cast<const device uint4*>(hidden),
              tok_base + t0,
              tc,
              row0,
              0,
              up_k_groups,
              lane,
              s_tgm + t0 * 32
          );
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
    UZU_UNROLL(full)
    for (uint i = 0; i < 2; ++i) {
      const uint t = sub_tok_tg + i * 16;
      if (t < tok_count) {
        for (uint a = 0; a < active; ++a)
          accum[i] += *reinterpret_cast<const threadgroup float4*>(tgm + (a * 32u + t) * 32u + c);
      }
    }
    if (s_base + GR_SIMDGROUPS < stream_count)
      threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  UZU_UNROLL(full)
  for (uint i = 0; i < 2; ++i) {
    const uint t = sub_tok_tg + i * 16;
    if (t < tok_count)
      gr_store_output_vec4(
          accum[i],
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
