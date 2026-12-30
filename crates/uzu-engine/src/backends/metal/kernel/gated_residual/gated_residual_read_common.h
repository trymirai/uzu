#pragma once

#include <metal_simdgroup_matrix>
#include <metal_stdlib>
#include "../common/cache_control.h"
#include "../common/defines.h"
#include "../common/dsl.h"
#include "../common/matmul.h"
#include "../common/sigmoid.h"
#include "../generated/gated_residual.h"
#include "../hadamard_transform/hadamard_transform.h"

using namespace metal;
using uzu::matmul::lane_cell;
using uzu::matmul::MetalMatmul;

constant constexpr uint GR_GROUP_SIZE = 64;

// Each G64 occupies four MXU packets. A packet holds either four words
// from one G64, or two words from each of the two independent H32 blocks.
// The caller passes the flat channel of this lane's first value.
template <uint GROUP, typename V>
METAL_FUNC void gr_quant_store(
    V values,
    coherent(device) device void* dst,
    coherent(device) device float* scales,
    size_t first
) {
  constexpr uint n = sizeof(V) / sizeof(float);
  constexpr uint mask = n == 8 ? 0b1001 : GROUP / n - 1;
  const auto x = reinterpret_cast<const thread float*>(&values);
  float amax = abs(x[0]);
  UZU_UNROLL(full)
  for (uint i = 1; i < n; ++i)
    amax = max(amax, abs(x[i]));
  if constexpr (n == 1) {
    amax = simd_max(amax);
  } else {
    UZU_UNROLL(full)
    for (uint bit = 1; bit <= mask; bit *= 2)
      if ((mask & bit) != 0)
        amax = max(amax, simd_shuffle_xor(amax, bit));
  }

  const float inv = amax > 0 ? 127.0f / amax : 0.0f;
  const size_t packet = first / 64 * 4 + first / 4 % 4;
  const uint word = first / 16 % 4;
  if constexpr (n == 1) {
    static_cast<coherent(device) device char*>(dst)[packet * 16 + word * 4 + first % 4] = char(rint(values * inv));
  } else {
    auto out = static_cast<coherent(device) device char4*>(dst) + packet * 4 + word;
    const auto blocks = reinterpret_cast<const thread float4*>(&values);
    UZU_UNROLL(full)
    for (uint i = 0; i < n / 4; ++i)
      out[i] = char4(rint(blocks[i] * inv));
  }
  if (first % GROUP == 0)
    scales[first / GROUP] = amax / 127.0f;
}

// A tile covers 16 output channels and either 64 INT8 or 32 BF16 inputs.
struct MxuTile {
  uint4 lo, hi;
  bfloat4 scale;
};

struct GrMatrix {
  const device void* weights;
  const device bfloat* scales;
  uint in_dim, out_dim;

  template <bool INT8, CachePolicy POLICY>
  METAL_FUNC MxuTile tile(uint row, uint g, ushort2 cell) const {
    const uint groups = in_dim / (INT8 ? 64u : 32u);
    const auto* base = static_cast<const device uint4*>(weights);
    const auto p = base + (row / 16u * groups + g) * 64u + cell.x * 4u + cell.y;
    MxuTile b = {};
    b.lo = load_cache_control<POLICY>(p);
    b.hi = load_cache_control<POLICY>(p + 32u);
    if constexpr (INT8) {
      const auto sc = reinterpret_cast<const device bfloat4*>(scales + g * out_dim + row + cell.y * 4u);
      b.scale = POLICY == CachePolicy::BypassL1L2 ? load_cache_control<POLICY>(sc) : *sc;
    }
    return b;
  }
};

struct MxuInput {
  uint4 lo, hi;
  float2 scale_lo, scale_hi;
};

// Keep the pointer types so the persistent path retains device coherence.
template <bool INT8, bool HALF_M, typename Input, typename Scales>
METAL_FUNC MxuInput gr_mxu_input(Input data, Scales scales, bool up, uint i, uint j, uint col) {
  MxuInput a = {};
  a.lo = data[i * 4u + col];
  // Pair adjacent words when the upper eight rows are unused.
  a.hi = HALF_M ? a.lo.yzwx : data[j * 4u + col];
  if constexpr (INT8) {
    auto scale = [&](uint k) { return up ? float2(scales[2 * k], scales[2 * k + 1]) : float2(scales[k]); };
    a.scale_lo = scale(i);
    a.scale_hi = HALF_M ? a.scale_lo : scale(j);
  }
  return a;
}

// Down can accumulate all 64 products before scaling. Up needs one
// scale per H32. Half panels share that path and broadcast the down scale.
template <bool INT8, bool HALF_M, bool FUSED>
METAL_FUNC void gr_mxu_mma(bool up, MxuInput a, MxuTile b, thread F32x8& acc) {
  if constexpr (!INT8) {
    const auto x0 = as_type<BF16x8>(a.lo), x1 = as_type<BF16x8>(a.hi);
    const auto w0 = as_type<BF16x8>(b.lo), w1 = as_type<BF16x8>(b.hi);
    acc = fgemm16x16x16(BF16x8(x0.lo, x1.lo), BF16x8(w0.lo, w1.lo), acc);
    acc = fgemm16x16x16(BF16x8(x0.hi, x1.hi), BF16x8(w0.hi, w1.hi), acc);
    return;
  }
  const float4 ws = float4(b.scale);
  auto x = [&](uint i) { return uint2(a.lo[i], a.hi[i]); };
  auto w = [&](uint i) { return uint2(b.lo[i], b.hi[i]); };
  if (!up && !HALF_M) {
    I32x8 c = igemm16x16x16(x(0), w(0), I32x8(0));
    c = igemm16x16x16(x(1), w(1), c);
    c = igemm16x16x16(x(2), w(2), c);
    const auto v = uzu::matmul::igemm_finish<FUSED, true>(x(3), w(3), c);
    acc.lo = fma(a.scale_lo.x * ws, v.lo, acc.lo);
    acc.hi = fma(a.scale_hi.x * ws, v.hi, acc.hi);
  } else if constexpr (FUSED && HALF_M) {
    const auto lo = igemm8x16x16_fp(a.lo.y, w(1), igemm8x16x16(a.lo.x, w(0), I32x4(0)));
    const auto hi = igemm8x16x16_fp(a.lo.w, w(3), igemm8x16x16(a.lo.z, w(2), I32x4(0)));
    acc.lo = fma(a.scale_lo.x * ws, lo, fma(a.scale_lo.y * ws, hi, acc.lo));
  } else {
    const auto lo = uzu::matmul::igemm_finish<FUSED, true>(x(1), w(1), igemm16x16x16(x(0), w(0), I32x8(0)));
    const auto hi = uzu::matmul::igemm_finish<FUSED, true>(x(3), w(3), igemm16x16x16(x(2), w(2), I32x8(0)));
    auto add = [&](float2 scale, float4 v0, float4 v1, float4 sum) {
      return fma(fma(v0, scale.x, v1 * scale.y), ws, sum);
    };
    acc.lo = add(a.scale_lo, lo.lo, hi.lo, acc.lo);
    if constexpr (!HALF_M)
      acc.hi = add(a.scale_hi, lo.hi, hi.hi, acc.hi);
  }
}

// One SIMD group projects up to 16 tokens onto one or two 16-channel tiles.
template <bool INT8, uint PANELS, uint TILES, typename Input>
METAL_FUNC void gr_project_simd(
    GrMatrix mat,
    Input act,
    uint tok_base,
    uint tok_count,
    uint first_row,
    uint g_begin,
    uint g_end,
    uint lane,
    threadgroup float* dst_tgm
) {
  const uint pkts_per_row = mat.in_dim / 8u;
  const ushort2 cell = lane_cell(lane);
  auto load_weight = [&](uint row, uint pkt) {
    const size_t index = size_t(row) * pkts_per_row + pkt;
    if constexpr (INT8) {
      const auto w = load_cache_control<CachePolicy::BypassL1>(static_cast<const device uint2*>(mat.weights) + index);
      // Bytes are biased by 128. Half precision has unit spacing at 1024.
      const uint2 bytes = (w >> (cell.x % 2 * 8)) & 0x00ff00ffu;
      return as_type<half4>(bytes | 0x64006400u) - 1152.0h;
    } else {
      const auto w = load_cache_control<CachePolicy::BypassL1>(static_cast<const device uint4*>(mat.weights) + index);
      const auto values = as_type<BF16x8>(w);
      return half4(cell.x % 2 ? values.odd : values.even);
    }
  };
  size_t a_row[PANELS];
  UZU_UNROLL(full)
  for (uint tp = 0; tp < PANELS; ++tp) {
    const uint ti = tok_base + min(tp * 8u + cell.x, tok_count - 1u);
    a_row[tp] = size_t(ti) * pkts_per_row;
  }

  for (uint tile = 0; tile < TILES; ++tile) {
    const uint row0 = first_row + tile * 16;
    uzu::matmul::Simd8Tile<PANELS> result{cell};
    auto input = [&](uint p, uint packet) { return act[a_row[p] + packet]; };
    auto weight = [&](uint r, uint i, uint packet) { return load_weight(row0 + r * 8 + cell.y * 2 + i, packet); };
    for (uint g = g_begin; g < g_end; ++g) {
      float2 scale[2] = {};
      if constexpr (INT8) {
        UZU_UNROLL(full)
        for (uint r = 0; r < 2; ++r) {
          const uint row = row0 + r * 8 + cell.y * 2;
          scale[r] = float2(*reinterpret_cast<const device bfloat2*>(mat.scales + size_t(g) * mat.out_dim + row));
        }
      }
      result.template accumulate<INT8>(g, 2, scale, input, weight);
    }
    result.store(tok_count, [&](uint t, uint col, float2 sum) {
      *reinterpret_cast<threadgroup float2*>(dst_tgm + t * 32 + tile * 16 + col) = sum;
    });
  }
}

// The three H32 layouts hold one value per lane, four adjacent channels,
// or two MXU fragments 16 channels apart. In the last layout the column
// bits of lane_cell are bits 0 and 3 of the SIMD lane.
template <typename V>
METAL_FUNC V gr_h32(V values, uint lane) {
  constexpr ushort n = sizeof(V) / sizeof(float);
  constexpr ushort mask = n == 8 ? 0b1001 : 32 / n - 1;
  hadamard::simdgroup_transform<n, 32 / n, mask>(lane, reinterpret_cast<thread float*>(&values));
  return values;
}

// Accumulate write gates from the normalized stream.
// A group that covers one stream writes partial sums. A group that covers
// the whole token can finish the gates directly.
struct GrWrite {
  uint outputs;
  vec<float, 8> sums = 0;

  METAL_FUNC void accumulate(const device bfloat* weights, uint stride, uint col, float4 x) thread {
    for (uint j = 0; j < outputs; ++j) {
      auto w = weights + size_t(j) * stride + col;
      sums[j] += dot(float4(*reinterpret_cast<const device bfloat4*>(w)), x);
    }
  }

  static METAL_FUNC float gate(float sum, uint streams) { return 2.0f * sigmoid(sum / float(streams)); }

  template <uint SG, bool PARTIAL>
  METAL_FUNC void store(device float* dst, threadgroup float* tmp, uint streams, uint sg, uint lane) const {
    for (uint j = 0; j < outputs; ++j) {
      float sum = simd_sum(sums[j]);
      if (lane == 0)
        tmp[sg * outputs + j] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lane < outputs) {
      float sum = 0;
      UZU_UNROLL(full)
      for (uint g = 0; g < SG; ++g)
        sum += tmp[g * outputs + lane];
      dst[lane] = PARTIAL ? sum : gate(sum, streams);
    }
  }
};

// A SIMD group or a whole threadgroup owns one (token, stream) row.
// Apply any pending write before RMS normalization. Keep the first two
// vectors per lane across the reduction and reread only the tail.
struct GrStream {
  device bfloat* stream;
  const device float* gates;
  const device bfloat* update;
  bool pending;
  const constant uzu::gated_residual::GatedResidualReadWeights* weights;
  uint width, streams;
  float epsilon, scale_offset;

  template <uint GROUPS, bool INT8, bool W8A8>
  METAL_FUNC float normalize(
      uint token,
      uint s,
      uint sg,
      uint lane,
      threadgroup float* partials,
      coherent(device) device bfloat* xn,
      coherent(device) device void* rotated,
      coherent(device) device float* scales,
      thread GrWrite* write = nullptr
  ) const {
    const uint row = token * streams + s;
    auto values = reinterpret_cast<device bfloat4*>(stream + size_t(row) * width);
    auto norm = reinterpret_cast<const device float4*>(weights->norm_scales + s * width);
    const float gate = pending ? gates[row] : 0;
    constexpr uint stride = GROUPS * 128;
    const uint rounds = div_ceil(width, stride);
    const uint first = sg * rounds * 32 + lane;
    constexpr uint keep = GROUPS > 1 ? 2 : 0;
    float4 cached[2];
    uint signs[2];
    float sq = 0;
    UZU_UNROLL(2)
    for (uint j = 0; j < rounds; ++j) {
      const uint i = first + j * 32;
      if (width % stride && i >= width / 4)
        break;
      float4 v = float4(values[i]);
      if (pending) {
        auto x = reinterpret_cast<const device bfloat4*>(update + size_t(token) * width);
        const bfloat4 updated = bfloat4(fma(gate, float4(x[i]), v));
        values[i] = updated;
        v = float4(updated);
      }
      if (j < keep) {
        cached[j] = v * (norm[i] + scale_offset);
        if constexpr (INT8)
          signs[j] = weights->down_input_signs[(s * width + i * 4) / 32];
      }
      sq += dot(v, v);
    }
    sq = simd_sum(sq);
    if constexpr (GROUPS > 1) {
      if (lane == 0)
        partials[sg] = sq;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      sq = simd_sum(lane < GROUPS ? partials[lane] : 0.0f);
    }
    const float inv = rsqrt(sq / float(width) + epsilon);
    UZU_UNROLL(2)
    for (uint j = 0; j < rounds; ++j) {
      const uint i = first + j * 32;
      if (width % stride && i >= width / 4)
        break;
      const float4 v = j < keep ? cached[j] : float4(values[i]) * (norm[i] + scale_offset);
      const bfloat4 n = bfloat4(v * inv);
      const uint col = s * width + i * 4;
      const size_t offset = size_t(row) * width + i * 4;
      if constexpr (!W8A8 || GROUPS > 1)
        *reinterpret_cast<coherent(device) device bfloat4*>(xn + offset) = n;
      if (write)
        write->accumulate(weights->write_weights, width * streams, col, float4(n));
      if constexpr (INT8) {
        const uint word = j < keep ? signs[j] : weights->down_input_signs[col / 32];
        const float4 r = gr_h32(hadamard::apply_signs(float4(n), word >> (col % 32)), lane);
        if constexpr (W8A8)
          gr_quant_store<64>(r, rotated, scales, offset);
        else if constexpr (GROUPS == 16)
          reinterpret_cast<coherent(device) device half4*>(rotated)[offset / 4] = half4(bfloat4(r));
        else
          reinterpret_cast<coherent(device) device bfloat4*>(rotated)[offset / 4] = bfloat4(r);
      }
    }
    return inv;
  }
};

METAL_FUNC float4 gr_sigmoid(float4 v) { return float4(sigmoid(v.x), sigmoid(v.y), sigmoid(v.z), sigmoid(v.w)); }

// Undo the down rotation, average streams, apply SiLU, and rotate for up.
template <bool INT8, typename V>
METAL_FUNC V gr_hidden(
    V values,
    const constant uzu::gated_residual::GatedResidualReadWeights& weights,
    uint first,
    float inv_streams,
    uint lane
) {
  if constexpr (INT8)
    values = gr_h32(values, lane);
  auto p = reinterpret_cast<thread float*>(&values);
  UZU_UNROLL(full)
  for (uint i = 0; i < sizeof(V) / sizeof(float); ++i) {
    const uint ch = first + (i / 4u) * 16u + i % 4u;
    float v = p[i];
    if constexpr (INT8)
      v = hadamard::apply_sign(v, weights.down_output_signs, ch);
    v *= inv_streams;
    v = float(bfloat(v * sigmoid(v)));
    if constexpr (INT8)
      v = hadamard::apply_sign(v, weights.up_input_signs, ch);
    p[i] = v;
  }
  if constexpr (INT8)
    values = gr_h32(values, lane);
  return values;
}

template <bool INT8, bool W8A8, typename V>
METAL_FUNC void gr_store_hidden(
    V sum,
    const constant uzu::gated_residual::GatedResidualReadWeights& weights,
    coherent(device) device void* hidden,
    coherent(device) device float* scales,
    uint tok,
    uint ch,
    uint rank,
    float inv_streams,
    uint lane
) {
  const V h = gr_hidden<INT8>(sum, weights, ch, inv_streams, lane);
  const size_t first = size_t(tok) * rank + ch;
  if constexpr (W8A8) {
    gr_quant_store<32>(h, hidden, scales, first);
  } else if constexpr (sizeof(V) == sizeof(float)) {
    static_cast<coherent(device) device bfloat*>(hidden)[first] = bfloat(h);
  } else {
    auto out = static_cast<coherent(device) device bfloat4*>(hidden) + first / 4;
    const auto blocks = reinterpret_cast<const thread float4*>(&h);
    UZU_UNROLL(full)
    for (uint i = 0; i < sizeof(V) / sizeof(float4); ++i)
      out[i * 4] = bfloat4(blocks[i]);
  }
}

// Each SIMD group handles four tokens, eight lanes per H32 block.
template <bool INT8>
METAL_FUNC float4 gr_up_stream_vec4(
    float4 val,
    const device uint* up_output_signs,
    const device bfloat* xn,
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
  const bfloat4 x_bf = *reinterpret_cast<const device bfloat4*>(xn + x_off);
  if constexpr (INT8) {
    val = gr_h32(val, lane);
    val = hadamard::apply_signs(val, up_output_signs, flat_s);
  }
  const float4 x = float4(x_bf);
  return gr_sigmoid(val) * x;
}

// Finalize one H32 block per eight lanes.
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
  const uint c = (lane & 7u) * 4u;
  const uint ch = ch_blk * 32u + c;
  float4 out = sum * inv_streams;
  if (has_output_rht) {
    out = hadamard::apply_signs(out, output_rht_signs, ch);
    out = gr_h32(out, lane);
  }
  *reinterpret_cast<device bfloat4*>(output + size_t(tok) * model_dim + ch) = bfloat4(out);
}
