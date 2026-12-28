#pragma once

#include <metal_simdgroup_matrix>
#include "../activation/activations.h"
#include "../common/cache_control.h"
#include "../common/defines.h"
#include "../common/dsl.h"
#include "../common/logit.h"
#include "../common/nax.h"
#include "../common/sigmoid.h"
#include "../common/trellis_tail_biting.h"
#include "../generated/moe.h"
#include "../hadamard_transform/hadamard_transform.h"

using namespace metal;
using uzu::moe::MoeExpertFormat;
using uzu::moe::MoeRoutingMode;
using uzu::moe::MoeTailBitingExpert;

// Widening a uint4 packet as two bfloat4 beats one eight-wide vector by 0.3-0.6 us.
METAL_FUNC float dot_packet(uint4 a, uint4 b) {
  return dot(float4(as_type<bfloat4>(a.xy)), float4(as_type<bfloat4>(b.xy))) +
         dot(float4(as_type<bfloat4>(a.zw)), float4(as_type<bfloat4>(b.zw)));
}

// At 128 in BF16 each mantissa increment is exactly one.
METAL_FUNC BF16x8 unpack_u4_to_bf16_plus128(uint w) {
  constexpr uint BIAS = 0x43004300u;
  uint p01 = ((w & 0x0000000Fu) | ((w & 0x000000F0u) << 12)) | BIAS;
  uint p23 = (((w >> 8) & 0x0000000Fu) | ((w & 0x0000F000u) << 4)) | BIAS;
  uint p45 = (((w >> 16) & 0x0000000Fu) | ((w >> 4) & 0x000F0000u)) | BIAS;
  uint p67 = ((w >> 24) & 0x0000000Fu) | ((w >> 12) & 0x000F0000u) | BIAS;
  return as_type<BF16x8>(uint4(p01, p23, p45, p67));
}

METAL_FUNC float sum_bf16x8(BF16x8 v) {
  float4 s = float4(v.lo) + float4(v.hi);
  return (s[0] + s[1]) + (s[2] + s[3]);
}

template <uint N>
struct U4Input {
  using Weights = uint __attribute__((ext_vector_type(N)));
  uint4 packets[N];
  float sum;

  template <typename XPtr>
  static METAL_FUNC U4Input load(XPtr x) {
    U4Input input;
    input.sum = 0;
    UZU_UNROLL(full)
    for (uint i = 0; i < N; ++i) {
      input.packets[i] = x[i];
      input.sum += sum_bf16x8(as_type<BF16x8>(input.packets[i]));
    }
    return input;
  }

  METAL_FUNC float dot(Weights weights) const {
    float d = 0;
    UZU_UNROLL(full)
    for (uint i = 0; i < N; ++i)
      d += dot_packet(packets[i], as_type<uint4>(unpack_u4_to_bf16_plus128(weights[i])));
    return d;
  }
};

struct ExpertActivation {
  ActivationType type;
  float alpha, gate_min, gate_max, up_min, up_max;
  bool has_gate_soft_cap;
  float gate_soft_cap;
  bool has_up_soft_cap;
  float up_soft_cap;

  METAL_FUNC float apply(float up, float gate) const {
    gate = min(max(gate, gate_min), gate_max);
    up = min(max(up, up_min), up_max);
    if (has_up_soft_cap)
      up = up_soft_cap * precise::tanh(up / up_soft_cap);
    if (type == ActivationType::SILU) {
      float value = has_gate_soft_cap ? gate_soft_cap * precise::tanh(gate / gate_soft_cap) : gate;
      return up * (value * sigmoid(alpha * gate));
    }
    return up * activate(gate, type, alpha);
  }
};

// Rebase normal E2M1 exponents into binary16. The two subnormal encodings are zero and 0.5.
METAL_FUNC half4 fp4(ushort4 codes) {
  ushort4 magnitude = codes & 7;
  ushort4 bits = select(magnitude * ushort(0x3800), (magnitude << 9) + ushort(0x3800), magnitude >= 2);
  return as_type<half4>(bits | ((codes & 8) << 12));
}

METAL_FUNC half e4m3(uchar bits) {
  ushort magnitude = bits & 127;
  if (magnitude == 127)
    return as_type<half>(ushort(0x7e00));
  half value = magnitude < 8 ? half(magnitude) * (1.0h / 512.0h) : as_type<half>(ushort((magnitude << 7) + 0x2000));
  return bits & 128 ? -value : value;
}

struct ExpertSlice {
  const device uint* w;
  const device uchar* scales;
  const device uchar* zp;
  uint in_dim, out_dim, groups, row_u32_stride;
  MoeExpertFormat expert_format;
  float global_scale;

  METAL_FUNC const device bfloat* affine_scales() const { return reinterpret_cast<const device bfloat*>(scales); }

  METAL_FUNC half origin(uint g, uint row) const {
    if (expert_format == MoeExpertFormat::Nvfp4)
      return 0;
    uint z = zp[g * (out_dim / 2) + row / 2];
    return as_type<half>(ushort(0x6400u | ((z >> ((row % 2) * 4)) & 15u)));
  }

  METAL_FUNC float scale(uint g, uint row) const {
    return expert_format == MoeExpertFormat::Nvfp4 ? global_scale : float(affine_scales()[g * out_dim + row]);
  }

  template <bool TILED>
  METAL_FUNC F16x8 unpack(uint word, half zero, uint row, uint packet) const {
    if constexpr (TILED) {
      if (expert_format == MoeExpertFormat::MiraiM) {
        // MoePrepareExperts packs MiraiM as (w0,w4),(w1,w5),(w2,w6),(w3,w7) per byte for staged W4A8 igemm.
        uint4 p = ((uint4(word) >> uint4(0, 8, 4, 12)) & 0x000f000fu) | 0x64006400u;
        half2 h02 = as_type<half2>(p.x), h13 = as_type<half2>(p.y);
        half2 h46 = as_type<half2>(p.z), h57 = as_type<half2>(p.w);
        return F16x8(half4(h02.x, h13.x, h02.y, h13.y), half4(h46.x, h57.x, h46.y, h57.y)) - zero;
      }
    }
    uint4 pairs;
    if constexpr (TILED) {
      pairs = (uint4(word) >> uint4(0, 4, 8, 12)) & 0x000f000fu;
    } else {
      uint4 bytes = (uint4(word) >> uint4(0, 8, 16, 24)) & 0xffu;
      pairs = (bytes & 15u) | ((bytes >> 4) << 16);
    }
    if (expert_format == MoeExpertFormat::Nvfp4) {
      half scale = e4m3(scales[row * (in_dim / 16) + packet / 2]);
      return F16x8(fp4(as_type<ushort4>(pairs.xy)), fp4(as_type<ushort4>(pairs.zw))) * scale;
    }
    return as_type<F16x8>(pairs | 0x64006400u) - zero;
  }

  template <uint Rows>
  METAL_FUNC void dequant_params(
      uint g,
      uint row,
      thread vec<float, Rows>& scale,
      thread vec<float, Rows>& zp128
  ) const {
    uint i = g * out_dim + row;
    scale = vec<float, Rows>(*reinterpret_cast<const device vec<bfloat, Rows>*>(affine_scales() + i));
    using Nibbles = conditional_t<Rows == 2, uchar, ushort>;
    uint z = *reinterpret_cast<const device Nibbles*>(zp + i / 2);
    UZU_UNROLL(full)
    for (uint j = 0; j < Rows; ++j)
      zp128[j] = 128.0f + float((z >> (4 * j)) & 15u);
  }
};

struct ExpertMatrix {
  const device uint* weights;
  const device uchar* scales;
  const device uchar* zero_points;
  const device float* global_scales;
  MoeExpertFormat expert_format;
  uint in_dim, out_dim;

  METAL_FUNC ExpertSlice expert(uint e) const {
    const bool nvfp4 = expert_format == MoeExpertFormat::Nvfp4;
    uint groups = div_ceil(in_dim, 64u);
    uint row_u32_stride = in_dim / 8u;
    return ExpertSlice{
        weights + size_t(e) * out_dim * row_u32_stride,
        scales + size_t(e) * out_dim * (nvfp4 ? in_dim / 16 : 2 * groups),
        nvfp4 ? nullptr : zero_points + size_t(e) * groups * (out_dim / 2),
        in_dim,
        out_dim,
        groups,
        row_u32_stride,
        expert_format,
        nvfp4 ? global_scales[e] : 1.0f
    };
  }
};

template <bool UP>
METAL_FUNC ExpertSlice expert_projection(
    const constant uzu::moe::MoeWeights& w,
    uint expert,
    uint num_shared,
    uint in_dim,
    uint out_dim,
    MoeExpertFormat format
) {
  expert = simd_broadcast_first(expert);
  const bool shared = expert < num_shared;
  const device uchar* weights = UP ? (shared ? w.shared_up_weights : w.routed_up_weights)
                                   : (shared ? w.shared_down_weights : w.routed_down_weights);
  const device uchar* scales =
      UP ? (shared ? w.shared_up_scales : w.routed_up_scales) : (shared ? w.shared_down_scales : w.routed_down_scales);
  const device uchar* zeros = UP ? (shared ? w.shared_up_zero_points : w.routed_up_zero_points)
                                 : (shared ? w.shared_down_zero_points : w.routed_down_zero_points);
  const device float* globals = UP ? (shared ? w.shared_up_global_scales : w.routed_up_global_scales)
                                   : (shared ? w.shared_down_global_scales : w.routed_down_global_scales);
  return ExpertMatrix{reinterpret_cast<const device uint*>(weights), scales, zeros, globals, format, in_dim, out_dim}
      .expert(shared ? expert : expert - num_shared);
}

struct TailBitingSlice {
  const device uint* codes;
  const device half* row_scales;
  uint in_dim, out_dim, tile_words, coarse_bits, fine_bits;
  float center, code_scale;
};

template <bool UP>
METAL_FUNC TailBitingSlice tail_biting_projection(
    const constant uzu::moe::MoeWeights& w,
    const device MoeTailBitingExpert* experts,
    uint expert,
    uint num_shared,
    uint in_dim,
    uint out_dim
) {
  expert = simd_broadcast_first(expert);
  const bool shared = expert < num_shared;
  const uint local_e = shared ? expert : expert - num_shared;
  const MoeTailBitingExpert desc = experts[expert];
  const device uchar* codes = UP ? (shared ? w.shared_up_weights : w.routed_up_weights)
                                 : (shared ? w.shared_down_weights : w.routed_down_weights);
  const device uchar* scales =
      UP ? (shared ? w.shared_up_scales : w.routed_up_scales) : (shared ? w.shared_down_scales : w.routed_down_scales);
  const uint coarse_bits = desc.bits & 0xffu;
  const uint fine_bits = desc.bits >> 8u;
  return TailBitingSlice{
      reinterpret_cast<const device uint*>(codes) + desc.code_offset_words,
      reinterpret_cast<const device half*>(scales) + size_t(local_e) * out_dim,
      in_dim,
      out_dim,
      2u * coarse_bits + 8u * fine_bits,
      coarse_bits,
      fine_bits,
      desc.center,
      desc.code_scale
  };
}

METAL_FUNC float4 activate_hidden_mirai_s_f32(
    float4 u,
    float4 g,
    ExpertActivation activation,
    const constant uzu::moe::MoeWeights& w,
    uint expert,
    uint hidden_dim,
    uint col,
    uint lane
) {
  u = hadamard::simdgroup_transform_vector(ushort(lane), u, 128u);
  g = hadamard::simdgroup_transform_vector(ushort(lane), g, 128u);
  const device uint* up_out = w.up_output_signs + size_t(expert) * ((2u * hidden_dim) / 32u);
  u = hadamard::apply_signs(u, up_out, col);
  g = hadamard::apply_signs(g, up_out, hidden_dim + col);
  float4 h;
  UZU_UNROLL(full)
  for (uint j = 0; j < 4u; ++j)
    h[j] = activation.apply(u[j], g[j]);
  const device uint* down_in = w.down_input_signs + size_t(expert) * (hidden_dim / 32u);
  h = hadamard::apply_signs(h, down_in, col);
  return hadamard::simdgroup_transform_vector(ushort(lane), h, 128u);
}

METAL_FUNC float activate_hidden_f32(
    float u,
    float g,
    ExpertActivation activation,
    MoeExpertFormat format,
    const constant uzu::moe::MoeWeights& w,
    uint hidden_dim,
    uint col,
    uint lane
) {
  if (format == MoeExpertFormat::MiraiM) {
    hadamard::simdgroup_transform<1, 32>(ushort(lane), &u);
    hadamard::simdgroup_transform<1, 32>(ushort(lane), &g);
    u = hadamard::apply_sign(u, w.up_output_signs, col);
    g = hadamard::apply_sign(g, w.up_output_signs, hidden_dim + col);
  }
  float h = activation.apply(u, g);
  if (format == MoeExpertFormat::MiraiM) {
    h = hadamard::apply_sign(h, w.down_input_signs, col);
    hadamard::simdgroup_transform<1, 32>(ushort(lane), &h);
  }
  return h;
}

METAL_FUNC bfloat activate_hidden(
    float u,
    float g,
    ExpertActivation activation,
    MoeExpertFormat format,
    const constant uzu::moe::MoeWeights& w,
    uint hidden_dim,
    uint col,
    uint lane
) {
  return bfloat(activate_hidden_f32(u, g, activation, format, w, hidden_dim, col, lane));
}

METAL_FUNC bfloat down_output(float v, MoeExpertFormat format, const device uint* signs, uint col, uint lane) {
  if (format == MoeExpertFormat::MiraiM) {
    hadamard::simdgroup_transform<1, 32>(ushort(lane), &v);
    v = hadamard::apply_sign(v, signs, col);
  }
  return bfloat(v);
}

// Keep 2-4 output rows per lane so every BypassL1L2 step maintains >=320 KiB in flight across the chip.
template <
    uint M,
    uint N,
    uint ROWS = (M == 1 ? 4u : 2u),
    CachePolicy CACHE = CachePolicy::BypassL1L2,
    typename XPtr,
    typename XBaseFn,
    typename EmitFn>
METAL_FUNC void project_dot_rows(
    ExpertSlice mat,
    XPtr x,
    XBaseFn x_base,
    uint row_start,
    uint row_count,
    uint lane,
    EmitFn emit
) {
  if (mat.expert_format == MoeExpertFormat::Nvfp4) {
    for (uint r = row_start; r < row_start + row_count; ++r) {
      float accum[M] = {};
      for (uint pkt = lane; pkt < mat.row_u32_stride; pkt += 32) {
        uint packed = mat.w[r * mat.row_u32_stride + pkt];
        uint4 values = as_type<uint4>(BF16x8(mat.unpack<false>(packed, 0, r, pkt)));
        UZU_UNROLL(full)
        for (uint t = 0; t < M; ++t)
          accum[t] += dot_packet(x[x_base(t) + pkt], values);
      }
      UZU_UNROLL(full)
      for (uint t = 0; t < M; ++t) {
        float sum = simd_sum(accum[t]);
        if (lane == 0)
          emit(t, r, sum * mat.global_scale);
      }
    }
    return;
  }
  using Input = U4Input<N>;
  using Weights = typename Input::Weights;
  auto weights = reinterpret_cast<const device Weights*>(mat.w);
  uint stride = mat.row_u32_stride / N;
  constexpr uint rows = ROWS;
  using Result = vec<float, rows>;

  // A short power-of-two row can share its SIMD group with independent rows.
  uint lanes = stride <= 32 && (stride & (stride - 1)) == 0 ? stride : 32u;
  uint groups = 32 / lanes, group = lane / lanes, k_lane = lane % lanes;
  if (group >= row_count)
    return;
  Input resident[M];
  if (stride == lanes) {
    UZU_UNROLL(full)
    for (uint t = 0; t < M; ++t)
      resident[t] = Input::load(x + x_base(t) + k_lane * N);
  }
  UZU_UNROLL(disable)
  for (uint r = 0; r < row_count; r += max(rows, groups)) {
    uint row = row_start + r + group;
    Result acc[M] = {};
    UZU_UNROLL(1)
    SPECIALIZED_STRIDED_FOR(uint, k, k_lane, 32u, stride) {
      Weights w[rows];
      UZU_UNROLL(full)
      for (uint j = 0; j < rows; ++j) {
        if (j * groups >= rows)
          break;
        w[j] = load_cache_control<CACHE>(weights + (row + j * groups) * stride + k);
      }
      Result scale, zp;
      mat.dequant_params<rows>(k * N / 8, row - group % rows, scale, zp);
      UZU_UNROLL(full)
      for (uint t = 0; t < M; ++t) {
        Input in = stride == lanes ? resident[t] : Input::load(x + x_base(t) + k * N);
        UZU_UNROLL(full)
        for (uint j = 0; j < rows; ++j) {
          if (j * groups >= rows)
            break;
          uint q = (group + j * groups) % rows;
          acc[t][j] = fma(scale[q], fma(-zp[q], in.sum, in.dot(w[j])), acc[t][j]);
        }
      }
    }
    UZU_UNROLL(full)
    for (uint t = 0; t < M; ++t) {
      Result v = acc[t];
      if (lanes == 32)
        v = simd_sum(v);
      else {
        UZU_UNROLL(full)
        for (uint step = 1; step < lanes; step *= 2)
          v += simd_shuffle_xor(v, step);
      }
      if (k_lane == 0) {
        UZU_UNROLL(full)
        for (uint j = 0; j < rows; ++j) {
          if (j * groups < rows)
            emit(t, row + j * groups, v[j]);
        }
      }
    }
  }
}

METAL_FUNC float shared_gate_logit(
    const device uint4* x_pkts,
    const constant uzu::moe::MoeWeights& weights,
    uint model_dim,
    uint lane
) {
  auto gate = reinterpret_cast<const device uint4*>(weights.gate_weights);
  float sum = 0.0f;
  for (uint k = lane; k < model_dim / 8; k += METAL_SIMD_SIZE)
    sum += dot_packet(x_pkts[k], gate[k]);
  return simd_sum(sum);
}

struct MoeRouter {
  uint num_shared, num_routed, num_routed_active;
  MoeRoutingMode mode;
  float weight_scale;
  const device float* expert_bias;

  template <uint REGS, typename RecordFn>
  METAL_FUNC void route_token_reg(
      device atomic_float* routed_logits,
      bool bias_gating,
      uint lane,
      RecordFn record_winner
  ) const {
    float held[REGS];
    UZU_UNROLL(full)
    for (uint i = 0; i < REGS; ++i) {
      uint e = i * 32 + lane;
      bool present = e < num_routed;
      float score = present ? atomic_load_explicit(routed_logits + e, memory_order_relaxed) : -INFINITY;
      if (present && mode != MoeRoutingMode::Softmax) {
        score = sigmoid(score);
        if (bias_gating)
          score += expert_bias[e];
      }
      held[i] = score;
    }

    for (uint rank = 0; rank < num_routed_active; ++rank) {
      Logit best = Logit::LOWEST;
      UZU_UNROLL(full)
      for (uint i = 0; i < REGS; ++i)
        best = held[i] > best.value ? Logit{held[i], i * 32 + lane} : best;
      Logit winner = SimdReduceMaxLogit::simd_reduce(best);
      UZU_UNROLL(full)
      for (uint i = 0; i < REGS; ++i)
        held[i] = i * 32 + lane == winner.index ? -INFINITY : held[i];
      record_winner(rank, winner);
    }
  }

  // <=512 experts stay in registers (8 regs for <=256, 16 for <=512); larger routers scan L2 in-place.
  template <typename RecordPair>
  METAL_FUNC void select(
      device atomic_float* routed_logits,
      coherent(device) device uint* ids,
      coherent(device) device float* scores,
      uint lane,
      RecordPair record_pair
  ) const {
    const bool bias_gating = mode == MoeRoutingMode::SigmoidBiasGating || mode == MoeRoutingMode::SigmoidBiasBoth;

    auto to_weight = [&](uint index, float key, float max_score) {
      if (mode == MoeRoutingMode::Softmax)
        return exp(key - max_score);
      if (mode == MoeRoutingMode::SigmoidBiasWeights)
        return key + expert_bias[index];
      return key;
    };

    uint winner_id = 0;
    float winner_key = -INFINITY;
    float max_score = -INFINITY;
    float weight_sum = 0.0f;
    auto record_winner = [&](uint rank, Logit winner) {
      if (mode == MoeRoutingMode::SigmoidBiasGating) {
        float logit = lane == 0 ? atomic_load_explicit(routed_logits + winner.index, memory_order_relaxed) : 0.0f;
        winner.value = sigmoid(simd_broadcast_first(logit));
      }
      if (num_routed_active <= 32) {
        if (lane == rank) {
          winner_id = winner.index;
          winner_key = winner.value;
        }
        return;
      }
      if (rank == 0)
        max_score = winner.value;
      if (lane == 0) {
        ids[num_shared + rank] = num_shared + winner.index;
        float weight = to_weight(winner.index, winner.value, max_score);
        scores[num_shared + rank] = weight;
        weight_sum += weight;
        record_pair(num_shared + rank, winner.index);
      }
    };

    if (num_routed <= 256) {
      route_token_reg<8>(routed_logits, bias_gating, lane, record_winner);
    } else if (num_routed <= 512) {
      route_token_reg<16>(routed_logits, bias_gating, lane, record_winner);
    } else {
      for (uint rank = 0; rank < num_routed_active; ++rank) {
        Logit best = Logit::LOWEST;
        for (uint e = lane; e < num_routed; e += 32) {
          float key = atomic_load_explicit(routed_logits + e, memory_order_relaxed);
          if (mode != MoeRoutingMode::Softmax && key != -INFINITY) {
            key = sigmoid(key);
            if (bias_gating)
              key += expert_bias[e];
          }
          best = key > best.value ? Logit{key, e} : best;
        }
        Logit winner = SimdReduceMaxLogit::simd_reduce(best);
        record_winner(rank, winner);
        if (lane == 0)
          atomic_store_explicit(routed_logits + winner.index, -INFINITY, memory_order_relaxed);
        simdgroup_barrier(mem_flags::mem_device);
      }
    }

    if (num_routed_active <= 32) {
      float top_score = simd_broadcast_first(winner_key);
      float weight = lane < num_routed_active ? to_weight(winner_id, winner_key, top_score) : 0.0f;
      float denom = simd_sum(weight) + (mode == MoeRoutingMode::Softmax ? 0.0f : 1e-6f);
      if (lane < num_routed_active) {
        ids[num_shared + lane] = num_shared + winner_id;
        scores[num_shared + lane] = (weight / denom) * weight_scale;
        record_pair(num_shared + lane, winner_id);
      }
    } else {
      simdgroup_barrier(mem_flags::mem_device);
      float denom = simd_broadcast_first(weight_sum) + (mode == MoeRoutingMode::Softmax ? 0.0f : 1e-6f);
      float scale = weight_scale / denom;
      for (uint slot = lane; slot < num_routed_active; slot += 32)
        scores[num_shared + slot] *= scale;
    }
  }
};

template <uint SIDE>
using Tile = float __attribute__((ext_vector_type(SIDE * SIDE / 32)));

METAL_FUNC ushort2 lane_cell(uint lane) {
  return ushort2((lane & 16) / 4 + (lane / 2) % 4, (lane & 8) / 4 + (lane & 1));
}

struct WorkChunk {
  uint expert, block_idx, pair_start, chunk_m;
  bool grouped;

  template <typename PairsPtr>
  METAL_FUNC uint2 token_slot(PairsPtr pairs, uint i) const {
    uint pair = grouped ? pairs[pair_start + i] : pair_start + (i << 8);
    return uint2(pair >> 8, pair & 0xffu);
  }
};

// Non-MXU batched projection: multiplies 16 output rows by up to 16 tokens using mixed-precision simdgroup 8x8 MMA.
template <typename PairsPtr, typename XPtr, typename InputRow, typename Store>
METAL_FUNC void project_simd8(
    PairsPtr grouped_pairs,
    WorkChunk w,
    ExpertSlice mat,
    XPtr input,
    uint row0,
    uint tok0,
    uint tok_count,
    uint lane,
    InputRow input_row,
    Store store
) {
  auto f32_elems = [](thread simdgroup_float8x8& m) -> thread float2& { return (thread float2&)m.thread_elements(); };
  auto f16_elems = [](thread simdgroup_half8x8& m) -> thread half2& { return (thread half2&)m.thread_elements(); };
  ushort2 cell = lane_cell(lane);
  uint panels = tok_count > 8 ? 2u : 1u;
  uint input_bases[2];
  UZU_UNROLL(full)
  for (uint tp = 0; tp < 2; ++tp) {
    uint ti = tok0 + min(tp * 8 + cell.x, tok_count - 1);
    input_bases[tp] = input_row(w.token_slot(grouped_pairs, ti)) * mat.row_u32_stride;
  }

  Tile<8> sums[2][2] = {};
  auto accumulate_group = [&](uint g, uint slices) {
    half origin[2][2];
    float2 scale[2];
    UZU_UNROLL(full)
    for (uint r = 0; r < 2; ++r) {
      uint rb = row0 + r * 8;
      uint row = rb + cell.y * 2;
      origin[r][0] = mat.origin(g, row);
      origin[r][1] = mat.origin(g, row + 1);
      scale[r] = float2(mat.scale(g, row), mat.scale(g, row + 1));
    }
    Tile<8> prods[2][2] = {};
    UZU_UNROLL(full)
    for (uint s = 0; s < slices; ++s) {
      uint pkt_base = g * 8 + s * 4;
      uint4 a[2];
      UZU_UNROLL(full)
      for (uint tp = 0; tp < 2; ++tp) {
        if (tp < panels)
          a[tp] = input[input_bases[tp] + pkt_base + cell.y];
      }
      uint weight_pkt = pkt_base + cell.x / 2;
      UZU_UNROLL(full)
      for (uint r = 0; r < 2; ++r) {
        uint rb = row0 + r * 8;
        uint w0 = mat.w[(rb + cell.y * 2) * mat.row_u32_stride + weight_pkt];
        uint w1 = mat.w[(rb + cell.y * 2 + 1) * mat.row_u32_stride + weight_pkt];
        uint4 b0 = as_type<uint4>(mat.unpack<false>(w0, origin[r][0], rb + cell.y * 2 + 0, weight_pkt));
        uint4 b1 = as_type<uint4>(mat.unpack<false>(w1, origin[r][1], rb + cell.y * 2 + 1, weight_pkt));
        UZU_UNROLL(full)
        for (uint tp = 0; tp < 2; ++tp) {
          if (tp >= panels)
            break;
          simdgroup_half8x8 tokens, experts;
          simdgroup_float8x8 out;
          f32_elems(out) = prods[r][tp];
          UZU_UNROLL(full)
          for (uint i = 0; i < 4; ++i) {
            f16_elems(tokens) = half2(as_type<bfloat2>(a[tp][i]));
            f16_elems(experts) = half2(as_type<half2>(b0[i])[cell.x % 2], as_type<half2>(b1[i])[cell.x % 2]);
            simdgroup_multiply_accumulate(out, tokens, experts, out);
          }
          prods[r][tp] = f32_elems(out);
        }
      }
    }
    UZU_UNROLL(full)
    for (uint r = 0; r < 2; ++r) {
      UZU_UNROLL(full)
      for (uint tp = 0; tp < 2; ++tp) {
        if (tp < panels)
          sums[r][tp] = fma(scale[r], prods[r][tp], sums[r][tp]);
      }
    }
  };
  UZU_UNROLL(1)
  for (uint g = 0; g < mat.in_dim / 64; ++g)
    accumulate_group(g, 2);
  if (mat.in_dim % 64)
    accumulate_group(mat.in_dim / 64, 1);

  UZU_UNROLL(full)
  for (uint tp = 0; tp < 2; ++tp) {
    uint t_rel = tp * 8 + cell.x;
    if (tp < panels && t_rel < tok_count) {
      UZU_UNROLL(full)
      for (uint r = 0; r < 2; ++r)
        store(t_rel, r * 8 + cell.y * 2, sums[r][tp]);
    }
  }
}

template <typename X, typename W>
METAL_FUNC void router_mma(X x, W w, uint pkt0, uint panels, uint lane, thread Tile<8> sums[2]) {
  auto elements = [](thread simdgroup_float8x8& m) -> thread float2& { return (thread float2&)m.thread_elements(); };
  ushort2 cell = lane_cell(lane);
  uint weight_pkt = pkt0 - cell.y + cell.x / 2;
  uint4 b0 = w(cell.y * 2, weight_pkt), b1 = w(cell.y * 2 + 1, weight_pkt);
  UZU_UNROLL(full)
  for (uint tp = 0; tp < 2; ++tp) {
    if (tp >= panels)
      break;
    uint4 a = x(tp * 8 + cell.x, pkt0);
    simdgroup_float8x8 tokens, experts, out;
    elements(out) = sums[tp];
    UZU_UNROLL(full)
    for (uint i = 0; i < 4; ++i) {
      elements(tokens) = float2(as_type<bfloat2>(a[i]));
      elements(experts) = float2(as_type<bfloat2>(b0[i])[cell.x % 2], as_type<bfloat2>(b1[i])[cell.x % 2]);
      simdgroup_multiply_accumulate(out, tokens, experts, out);
    }
    sums[tp] = elements(out);
  }
}

METAL_FUNC uint stripe_columns(uint model_dim, uint stripe) {
  return model_dim % 256 ? min(256u, model_dim - stripe * 256) : 256u;
}

template <typename X, typename W>
METAL_FUNC void router_mma(X x, W w, uint pkt0, uint panels, uint lane, thread Tile<16> sums[2]) {
  ushort2 cell = lane_cell(lane);
  BF16x8 b[2][2], a[2][2][2];
  UZU_UNROLL(full)
  for (uint s = 0; s < 2; ++s) {
    uint pkt = pkt0 + s * 4u;
    UZU_UNROLL(full)
    for (uint h = 0; h < 2; ++h)
      b[s][h] = as_type<BF16x8>(w(cell.x + h * 8, pkt));
    UZU_UNROLL(full)
    for (uint tp = 0; tp < 2; ++tp) {
      if (tp >= panels)
        break;
      UZU_UNROLL(full)
      for (uint h = 0; h < 2; ++h)
        a[tp][s][h] = as_type<BF16x8>(x(tp * 16 + cell.x + h * 8, pkt));
    }
  }
  UZU_UNROLL(full)
  for (uint s = 0; s < 2; ++s) {
    UZU_UNROLL(full)
    for (uint tp = 0; tp < 2; ++tp) {
      if (tp >= panels)
        break;
      sums[tp] = fgemm16x16x16(BF16x8(a[tp][s][0].lo, a[tp][s][1].lo), BF16x8(b[s][0].lo, b[s][1].lo), sums[tp]);
      sums[tp] = fgemm16x16x16(BF16x8(a[tp][s][0].hi, a[tp][s][1].hi), BF16x8(b[s][0].hi, b[s][1].hi), sums[tp]);
    }
  }
}

// Each SIMDgroup projects 16 channels for one or two panels of up to 16 tokens.
// A batch of at most eight can leave the upper half of the MXU result unused.
template <uint PANELS, typename PairsPtr, typename XPtr, typename InputRow, typename Store>
METAL_FUNC void project_nax(
    PairsPtr grouped_pairs,
    WorkChunk w,
    ExpertSlice mat,
    XPtr input,
    uint row0,
    uint lane,
    InputRow input_row,
    Store store,
    bool half_m = false
) {
  ushort2 cell = lane_cell(lane);
  auto token_row = [&](uint p, uint h) { return p * 16 + cell.x + h * 8; };
  const bool small_affine = half_m && mat.expert_format == MoeExpertFormat::MiraiM;
  const uint token_halves = half_m ? 1u : 2u;
  const uint weight_rows[2] = {row0 + cell.x, row0 + cell.x + 8u};
  uint input_bases[PANELS][2];
  UZU_UNROLL(full)
  for (uint h = 0; h < token_halves; ++h) {
    UZU_UNROLL(full)
    for (uint p = 0; p < PANELS; ++p) {
      auto pair = w.token_slot(grouped_pairs, min(token_row(p, h), w.chunk_m - 1));
      input_bases[p][h] = input_row(pair) * mat.row_u32_stride;
    }
  }

  Tile<16> sums[PANELS] = {};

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
    UZU_UNROLL(full)
    for (uint h = 0; h < 2; ++h)
      origin[h] = mat.origin(g, weight_rows[h]);
    F16x8 b0[2], b1[2];
    UZU_UNROLL(full)
    for (uint k = 0; k < slices; ++k) {
      b0[k] = mat.unpack<true>(words[k * 2], origin[0], weight_rows[0], g * 8 + k * 4 + cell.y);
      b1[k] = mat.unpack<true>(words[k * 2 + 1], origin[1], weight_rows[1], g * 8 + k * 4 + cell.y);
    }
    float4 scale(mat.global_scale);
    if (mat.expert_format != MoeExpertFormat::Nvfp4) {
      // Small decode batches visit each expert tile only once. Keep these
      // one-use loads from evicting reusable activations from L2.
      const auto p = reinterpret_cast<const device bfloat4*>(mat.affine_scales() + g * mat.out_dim + row0 + cell.y * 4);
      scale = float4(small_affine ? load_cache_control<CachePolicy::BypassL1L2>(p) : *p);
    }
    UZU_UNROLL(full)
    for (uint p = 0; p < PANELS; ++p) {
      BF16x8 a0[2], a1[2];
      UZU_UNROLL(full)
      for (uint k = 0; k < slices; ++k) {
        uint pkt = g * 8 + k * 4 + cell.y;
        a0[k] = as_type<BF16x8>(input[input_bases[p][0] + pkt]);
        // Reuse the other half of the same packet for the unused MXU rows.
        a1[k] = half_m ? BF16x8(a0[k].hi, a0[k].lo) : as_type<BF16x8>(input[input_bases[p][1] + pkt]);
      }
      Tile<16> product = {};
      UZU_UNROLL(full)
      for (uint k = 0; k < slices; ++k) {
        product = fgemm16x16x16(BF16x8(a0[k].lo, a1[k].lo), F16x8(b0[k].lo, b1[k].lo), product);
        product = fgemm16x16x16(BF16x8(a0[k].hi, a1[k].hi), F16x8(b0[k].hi, b1[k].hi), product);
      }
      sums[p].lo = fma(scale, product.lo, sums[p].lo);
      if (!half_m)
        sums[p].hi = fma(scale, product.hi, sums[p].hi);
    }
  };
  if (small_affine && mat.in_dim % (4u * 64u) == 0u) {
    // With half the live inputs and sums, four G64 groups fit in flight.
    UZU_UNROLL(4)
    for (uint g = 0; g < mat.in_dim / 64; ++g)
      accumulate_group(g, 2);
  } else if constexpr (PANELS == 1) {
    UZU_UNROLL(2)
    for (uint g = 0; g < mat.in_dim / 64; ++g)
      accumulate_group(g, 2);
  } else {
    UZU_UNROLL(1)
    for (uint g = 0; g < mat.in_dim / 64; ++g)
      accumulate_group(g, 2);
  }
  if (mat.in_dim % 64)
    accumulate_group(mat.in_dim / 64, 1);

  UZU_UNROLL(full)
  for (uint p = 0; p < PANELS; ++p) {
    UZU_UNROLL(full)
    for (uint h = 0; h < token_halves; ++h) {
      uint i = token_row(p, h);
      if (i < w.chunk_m)
        store(i, cell.y * 4, h ? sums[p].hi : sums[p].lo);
    }
  }
}

METAL_FUNC half4 biased_bytes(uint word) {
  const uint2 pairs = uint2(word, word >> 8u) & 0x00ff00ffu;
  return as_type<half4>(pairs | 0x64006400u).xzyw;
}

METAL_FUNC float sym_int8_scale(float max_abs) { return isfinite(max_abs) && max_abs > 0.0f ? max_abs / 127.0f : 1.0f; }

METAL_FUNC int8_t quantize_sym_int8(float v, float scale) {
  return static_cast<int8_t>(clamp(round(v / scale), -127.0f, 127.0f));
}

template <uint N>
struct QuantizedGroup {
  vec<int8_t, N> q;
  float2 scale;
};

template <uint N>
METAL_FUNC QuantizedGroup<N> quantize_simd_group(vec<float, N> v) {
  float lane_max = 0.0f;
  UZU_UNROLL(full)
  for (uint i = 0; i < N; ++i)
    lane_max = max(lane_max, fabs(v[i]));
  const float s = sym_int8_scale(simd_max(lane_max));
  vec<int8_t, N> q;
  int lane_sum = 0;
  UZU_UNROLL(full)
  for (uint i = 0; i < N; ++i) {
    q[i] = quantize_sym_int8(v[i], s);
    lane_sum += int(q[i]);
  }
  return {q, float2(s, -float(simd_sum(lane_sum)))};
}

// Shared dual-issue K-loop for MiraiS tail-biting tiles: dual-issues t0 & t1 via Coarse8/10/12Pair or Fine3Pair,
// streaming one K-phase at a time so right weights stay in 2 regs and overlap integer decode with NAX igemm.
template <typename OnGroupStart, typename OnPair, typename OnGroupEnd>
METAL_FUNC void for_each_tail_biting_k_group(
    TailBitingSlice mat,
    const device uint* tile_row,
    bool cache_l2,
    uint lane,
    OnGroupStart on_group_start,
    OnPair on_pair,
    OnGroupEnd on_group_end
) {
  ushort2 cell = lane_cell(lane);
  const uint prev_x = (cell.x + 7u) & 7u;
  const uint prev_lane = ((prev_x & 4u) << 2u) | (lane & 9u) | ((prev_x & 3u) << 1u);
  const uint groups = mat.in_dim / 128u;
  const uint rate_mode =
      mat.fine_bits == 0u
          ? (mat.coarse_bits == 8u ? 0u : (mat.coarse_bits == 10u ? 1u : (mat.coarse_bits == 12u ? 2u : 5u)))
          : (mat.fine_bits == 3u ? 3u : ((mat.fine_bits == 2u && mat.coarse_bits == 6u) ? 4u : 5u));

  // Coarse8Pair loads 1 contiguous 64B-aligned uint2 per lane (BypassL1L2); sub-64B strided words stay L1-cached.
  auto load_u1 = [&](const device uint* p) -> uint { return *p; };
  auto load_u2 = [&](const device uint* p) -> uint2 {
    auto ptr = reinterpret_cast<const device uint2*>(p);
    return cache_l2 ? load_cache_control<CachePolicy::BypassL1>(ptr) : load_cache_control<CachePolicy::BypassL1L2>(ptr);
  };

  auto run_pipelined = [&](auto tag) {
    using Pair = decltype(tag);
    const device uint* t_init = tile_row + size_t(cell.y) * Pair::WORDS;
    auto r0 = Pair::load_raw(t_init, cell.x, load_u1, load_u2);
    auto r1 = Pair::load_raw(t_init + 4u * Pair::WORDS, cell.x, load_u1, load_u2);
    UZU_UNROLL(1)
    for (uint g = 0; g < groups; ++g) {
      on_group_start();
      const uint k0 = g * 8u;
      auto p0 = Pair::from_raw(r0, cell.x, prev_lane);
      auto p1 = Pair::from_raw(r1, cell.x, prev_lane);
      if (g + 1u < groups) {
        const device uint* nt0 = tile_row + size_t(k0 + 8u + cell.y) * Pair::WORDS;
        r0 = Pair::load_raw(nt0, cell.x, load_u1, load_u2);
        r1 = Pair::load_raw(nt0 + 4u * Pair::WORDS, cell.x, load_u1, load_u2);
      }
      on_pair(p0, k0);
      on_pair(p1, k0 + 4u);
      on_group_end(g);
    }
  };

  auto run_dual = [&](auto tag) {
    using Pair = decltype(tag);
    UZU_UNROLL(1)
    for (uint g = 0; g < groups; ++g) {
      on_group_start();
      const uint k0 = g * 8u;
      const device uint* t0 = tile_row + size_t(k0 + cell.y) * Pair::WORDS;
      const device uint* t1 = t0 + 4u * Pair::WORDS;
      auto r0 = Pair::load_raw(t0, cell.x, load_u1, load_u2);
      auto r1 = Pair::load_raw(t1, cell.x, load_u1, load_u2);
      on_pair(Pair::from_raw(r0, cell.x, prev_lane), k0);
      on_pair(Pair::from_raw(r1, cell.x, prev_lane), k0 + 4u);
      on_group_end(g);
    }
  };

  if (rate_mode == 0u) {
    run_pipelined(uzu::trellis_tail_biting::Coarse8Pair{});
  } else if (rate_mode == 1u) {
    run_pipelined(uzu::trellis_tail_biting::Coarse10Pair{});
  } else if (rate_mode == 2u) {
    run_pipelined(uzu::trellis_tail_biting::Coarse12Pair{});
  } else if (rate_mode == 3u) {
    run_dual(uzu::trellis_tail_biting::Fine3Pair{});
  } else if (rate_mode == 4u) {
    run_dual(uzu::trellis_tail_biting::Fine2C6Pair{});
  } else {
    UZU_UNROLL(1)
    for (uint g = 0; g < groups; ++g) {
      on_group_start();
      UZU_UNROLL(1)
      for (uint sub = 0; sub < 2u; ++sub) {
        const uint k_u4 = g * 8u + sub * 4u;
        const device uint* tile_ptr = tile_row + size_t(k_u4 + cell.y) * mat.tile_words;
        struct BoundPair {
          const device uint* tile;
          uint pair_idx, coarse_bits, fine_bits;
          METAL_FUNC uint2 decode_phase(uint phase) const {
            return uint2(
                uzu::trellis_tail_biting::levels(tile, 8u * pair_idx + phase, coarse_bits, fine_bits),
                uzu::trellis_tail_biting::levels(tile, 8u * pair_idx + 4u + phase, coarse_bits, fine_bits)
            );
          }
        };
        on_pair(BoundPair{tile_ptr, cell.x, mat.coarse_bits, mat.fine_bits}, k_u4);
      }
      on_group_end(g);
    }
  }
}

// SIMD dot product for MiraiS: multiplies R_TILES*16 output rows by M (1 or 2) BF16 tokens.
template <uint M, uint R_TILES = 2, typename XPtr, typename InputRow, typename Emit>
METAL_FUNC void project_mirai_s_dot(
    TailBitingSlice mat,
    XPtr input,
    const thread uint2 (&pairs)[M],
    uint row0,
    bool cache_l2,
    uint lane,
    InputRow input_row,
    Emit emit
) {
  ushort2 cell = lane_cell(lane);
  const uint k_tiles = mat.in_dim / 16u;
  const uint in_stride = mat.in_dim / 8u;
  uint input_bases[M];
  UZU_UNROLL(full)
  for (uint t = 0; t < M; ++t)
    input_bases[t] = input_row(pairs[t]) * in_stride + cell.y * 2u;

  float sum_x[M] = {};
  UZU_UNROLL(1)
  for (uint r_tile = 0; r_tile < R_TILES; ++r_tile) {
    const uint r_off = r_tile * 16u;
    const device uint* tile_row = mat.codes + size_t(((row0 + r_off) / 16u) * k_tiles) * mat.tile_words;
    float2 acc[M] = {};

    for_each_tail_biting_k_group(
        mat,
        tile_row,
        cache_l2,
        lane,
        [] {},
        [&](auto pair, uint k_u4) {
          UZU_UNROLL(full)
          for (uint half_k = 0; half_k < 2u; ++half_k) {
            BF16x8 a[M];
            UZU_UNROLL(full)
            for (uint t = 0; t < M; ++t) {
              a[t] = as_type<BF16x8>(input[input_bases[t] + k_u4 * 2u + half_k]);
              if (r_tile == 0u)
                sum_x[t] += sum_bf16x8(a[t]);
            }
            UZU_UNROLL(full)
            for (uint sub_p = 0; sub_p < 2u; ++sub_p) {
              uint2 bp = pair.decode_phase(half_k * 2u + sub_p);
              float4 w0 = float4(biased_bytes(bp.x));
              float4 w1 = float4(biased_bytes(bp.y));
              UZU_UNROLL(full)
              for (uint t = 0; t < M; ++t) {
                float4 x4 = sub_p == 0u ? float4(a[t].lo) : float4(a[t].hi);
                acc[t][0] += dot(x4, w0);
                acc[t][1] += dot(x4, w1);
              }
            }
          }
        },
        [](uint) {}
    );

    const float bias_center = 1024.0f + mat.center;
    UZU_UNROLL(full)
    for (uint t = 0; t < M; ++t) {
      float2 v = acc[t] - bias_center * sum_x[t];
      v += simd_shuffle_xor(v, 1u);
      v += simd_shuffle_xor(v, 8u);
      if (cell.y == 0u) {
        uint r0 = r_off + 2u * cell.x;
        emit(t, r0, v[0] * float(mat.row_scales[row0 + r0]) * mat.code_scale);
        emit(t, r0 + 1u, v[1] * float(mat.row_scales[row0 + r0 + 1u]) * mat.code_scale);
      }
    }
  }
}

// NAX INT8 MiraiS projection (G_A=128): multiplies R_TILES*16 output rows by 1..32 contiguous int8 tokens.
// NARROW uses igemm8x16x16<true, false> (<=8 tokens); wide uses igemm16x16x16<true, false> (PANELS=1,2).
template <
    uint PANELS,
    bool NARROW,
    uint R_TILES = 2,
    typename PairsPtr,
    typename XPtr,
    typename ScalesPtr,
    typename InputRow,
    typename Store>
METAL_FUNC void project_mirai_s_nax_int8(
    PairsPtr routes,
    WorkChunk w,
    TailBitingSlice mat,
    XPtr q_input_u4,
    ScalesPtr q_scales,
    uint row0,
    bool cache_l2,
    uint lane,
    InputRow input_row,
    Store store
) {
  ushort2 cell = lane_cell(lane);
  const uint k_tiles = mat.in_dim / 16u;
  const uint u4_stride = mat.in_dim / 16u;
  const bool even = cell.y < 2u;
  const uint col_out = (cell.y & 1u) * 8u + (even ? 0u : 4u);

  if constexpr (NARROW) {
    uint base_in = input_row(w.token_slot(routes, min(uint(cell.x), w.chunk_m - 1u))) * u4_stride + cell.y;
    UZU_UNROLL(1)
    for (uint r_tile = 0; r_tile < R_TILES; ++r_tile) {
      const uint r_off = r_tile * 16u;
      const device uint* tile_row = mat.codes + size_t(((row0 + r_off) / 16u) * k_tiles) * mat.tile_words;
      F32x4 sum = {};
      I32x4 prod;

      for_each_tail_biting_k_group(
          mat,
          tile_row,
          cache_l2,
          lane,
          [&] { prod = I32x4(0); },
          [&](auto pair, uint k_u4) {
            uint4 a = q_input_u4[base_in + k_u4];
            UZU_UNROLL(full)
            for (uint phase = 0; phase < 4u; ++phase)
              prod = igemm8x16x16<true, false>(a[phase], pair.decode_phase(phase), prod);
          },
          [&](uint g) {
            float2 sa = q_scales[(base_in >> 3u) + g];
            sum = fma(sa.x, fma(mat.center, sa.y, float4(prod)), sum);
          }
      );

      const float4 sc =
          float4(*reinterpret_cast<const device half4*>(mat.row_scales + row0 + r_off + col_out)) * mat.code_scale;
      float4 peer = simd_shuffle_xor(sum, 8);
      float4 ordered = (even ? float4(sum.x, peer.x, sum.y, peer.y) : float4(peer.z, sum.z, peer.w, sum.w)) * sc;
      if (cell.x < w.chunk_m)
        store(cell.x, r_off + col_out, ordered);
    }
    return;
  }

  auto token_row = [&](uint p, uint h) { return p * 16u + cell.x + h * 8u; };
  uint base_in[PANELS][2];
  UZU_UNROLL(full)
  for (uint h = 0; h < 2u; ++h) {
    UZU_UNROLL(full)
    for (uint p = 0; p < PANELS; ++p) {
      uint row_idx = input_row(w.token_slot(routes, min(token_row(p, h), w.chunk_m - 1u)));
      base_in[p][h] = row_idx * u4_stride + cell.y;
    }
  }

  UZU_UNROLL(1)
  for (uint r_tile = 0; r_tile < R_TILES; ++r_tile) {
    const uint r_off = r_tile * 16u;
    const device uint* tile_row = mat.codes + size_t(((row0 + r_off) / 16u) * k_tiles) * mat.tile_words;
    Tile<16> sums[PANELS] = {};
    I32x8 prod[PANELS];

    for_each_tail_biting_k_group(
        mat,
        tile_row,
        cache_l2,
        lane,
        [&] {
          UZU_UNROLL(full)
          for (uint p = 0; p < PANELS; ++p)
            prod[p] = I32x8(0);
        },
        [&](auto pair, uint k_u4) {
          uint4 a0[PANELS], a1[PANELS];
          UZU_UNROLL(full)
          for (uint p = 0; p < PANELS; ++p) {
            a0[p] = q_input_u4[base_in[p][0] + k_u4];
            a1[p] = q_input_u4[base_in[p][1] + k_u4];
          }
          UZU_UNROLL(full)
          for (uint phase = 0; phase < 4u; ++phase) {
            uint2 b = pair.decode_phase(phase);
            UZU_UNROLL(full)
            for (uint p = 0; p < PANELS; ++p)
              prod[p] = igemm16x16x16<true, false>(uint2(a0[p][phase], a1[p][phase]), b, prod[p]);
          }
        },
        [&](uint g) {
          UZU_UNROLL(full)
          for (uint p = 0; p < PANELS; ++p) {
            float2 sa0 = q_scales[(base_in[p][0] >> 3u) + g];
            float2 sa1 = q_scales[(base_in[p][1] >> 3u) + g];
            sums[p].lo = fma(sa0.x, fma(mat.center, sa0.y, float4(prod[p].lo)), sums[p].lo);
            sums[p].hi = fma(sa1.x, fma(mat.center, sa1.y, float4(prod[p].hi)), sums[p].hi);
          }
        }
    );

    const float4 sc =
        float4(*reinterpret_cast<const device half4*>(mat.row_scales + row0 + r_off + col_out)) * mat.code_scale;
    UZU_UNROLL(full)
    for (uint p = 0; p < PANELS; ++p) {
      UZU_UNROLL(full)
      for (uint h = 0; h < 2u; ++h) {
        float4 v = h ? sums[p].hi : sums[p].lo;
        float4 peer = simd_shuffle_xor(v, 8);
        float4 ordered = (even ? float4(v.x, peer.x, v.y, peer.y) : float4(peer.z, v.z, peer.w, v.w)) * sc;
        uint i = token_row(p, h);
        if (i < w.chunk_m)
          store(i, r_off + col_out, ordered);
      }
    }
  }
}

// Non-MXU MiraiS projection: multiplies R_TILES*16 output rows by 1..8*PANELS tokens from BF16 rotated activations.
// Uses the shared zero-overlap *Pair trellis decoders (for_each_tail_biting_k_group) with transposed W * X^T
// simdgroup_half8x8 MMAs (unsigned byte levels in half, center subtracted once in FP32 epilogue).
template <uint R_TILES = 2, uint PANELS = 1, typename PairsPtr, typename XPtr, typename InputRow, typename Store>
METAL_FUNC void project_mirai_s_simd(
    PairsPtr routes,
    WorkChunk w,
    TailBitingSlice mat,
    XPtr input,
    uint row0,
    uint tok0,
    uint tok_count,
    uint lane,
    InputRow input_row,
    Store store
) {
  if (tok_count == 1u) {
    uint2 pairs[1] = {w.token_slot(routes, tok0)};
    project_mirai_s_dot<1u, R_TILES>(mat, input, pairs, row0, false, lane, input_row, store);
    return;
  }

  auto f32_elems = [](thread simdgroup_float8x8& m) -> thread float2& { return (thread float2&)m.thread_elements(); };
  auto f16_elems = [](thread simdgroup_half8x8& m) -> thread half2& { return (thread half2&)m.thread_elements(); };
  ushort2 cell = lane_cell(lane);
  const uint k_tiles = mat.in_dim / 16u;
  const uint in_stride = mat.in_dim / 8u;
  const bool odd_k = (cell.x & 1u) != 0u;

  uint in_base[PANELS][2];
  UZU_UNROLL(full)
  for (uint tp = 0u; tp < PANELS; ++tp) {
    UZU_UNROLL(full)
    for (uint s = 0u; s < 2u; ++s) {
      uint ti = tok0 + min(tp * 8u + cell.y * 2u + s, tok_count - 1u);
      in_base[tp][s] = input_row(w.token_slot(routes, ti)) * in_stride + cell.x;
    }
  }

  float2 sum_x[PANELS] = {};
  UZU_UNROLL(1)
  for (uint r_tile = 0u; r_tile < R_TILES; ++r_tile) {
    const uint r_off = r_tile * 16u;
    const device uint* tile_row = mat.codes + size_t(((row0 + r_off) / 16u) * k_tiles) * mat.tile_words;
    Tile<8> acc_even[PANELS] = {};
    Tile<8> acc_odd[PANELS] = {};

    for_each_tail_biting_k_group(
        mat,
        tile_row,
        false,
        lane,
        [] {},
        [&](auto pair, uint k_u4) {
          half4 h0_lo[PANELS], h0_hi[PANELS], h1_lo[PANELS], h1_hi[PANELS];
          auto load_half_cols = [&](uint4 u, thread half4& lo, thread half4& hi) {
            bfloat2 p0 = as_type<bfloat2>(u.x);
            bfloat2 p1 = as_type<bfloat2>(u.y);
            bfloat2 p2 = as_type<bfloat2>(u.z);
            bfloat2 p3 = as_type<bfloat2>(u.w);
            half4 ev(half(p0.x), half(p1.x), half(p2.x), half(p3.x));
            half4 od(half(p0.y), half(p1.y), half(p2.y), half(p3.y));
            half4 mine = odd_k ? od : ev;
            half4 peer = simd_shuffle_xor(odd_k ? ev : od, 2u);
            lo = odd_k ? peer : mine;
            hi = odd_k ? mine : peer;
          };
          UZU_UNROLL(full)
          for (uint tp = 0u; tp < PANELS; ++tp) {
            uint4 u0 = input[in_base[tp][0] + k_u4 * 2u];
            uint4 u1 = input[in_base[tp][1] + k_u4 * 2u];
            if (r_tile == 0u) {
              sum_x[tp].x += sum_bf16x8(as_type<BF16x8>(u0));
              sum_x[tp].y += sum_bf16x8(as_type<BF16x8>(u1));
            }
            load_half_cols(u0, h0_lo[tp], h0_hi[tp]);
            load_half_cols(u1, h1_lo[tp], h1_hi[tp]);
          }

          UZU_UNROLL(full)
          for (uint phase = 0u; phase < 4u; ++phase) {
            uint2 bp = pair.decode_phase(phase);
            half4 w0 = half4(as_type<uchar4>(bp.x));
            half4 w1 = half4(as_type<uchar4>(bp.y));
            simdgroup_half8x8 a_e0, a_e1, a_o0, a_o1;
            f16_elems(a_e0) = half2(w0.x, w0.y);
            f16_elems(a_e1) = half2(w0.z, w0.w);
            f16_elems(a_o0) = half2(w1.x, w1.y);
            f16_elems(a_o1) = half2(w1.z, w1.w);
            UZU_UNROLL(full)
            for (uint tp = 0u; tp < PANELS; ++tp) {
              half4 x0 = phase < 2u ? h0_lo[tp] : h0_hi[tp];
              half4 x1 = phase < 2u ? h1_lo[tp] : h1_hi[tp];
              uint idx = (phase & 1u) * 2u;
              simdgroup_half8x8 b0, b1;
              f16_elems(b0) = half2(x0[idx], x1[idx]);
              f16_elems(b1) = half2(x0[idx + 1u], x1[idx + 1u]);
              simdgroup_float8x8 out_e, out_o;
              f32_elems(out_e) = acc_even[tp];
              f32_elems(out_o) = acc_odd[tp];
              simdgroup_multiply_accumulate(out_e, a_e0, b0, out_e);
              simdgroup_multiply_accumulate(out_e, a_e1, b1, out_e);
              simdgroup_multiply_accumulate(out_o, a_o0, b0, out_o);
              simdgroup_multiply_accumulate(out_o, a_o1, b1, out_o);
              acc_even[tp] = f32_elems(out_e);
              acc_odd[tp] = f32_elems(out_o);
            }
          }
        },
        [](uint) {}
    );

    if (r_tile == 0u) {
      UZU_UNROLL(full)
      for (uint tp = 0u; tp < PANELS; ++tp) {
        sum_x[tp] += simd_shuffle_xor(sum_x[tp], 2u);
        sum_x[tp] += simd_shuffle_xor(sum_x[tp], 4u);
        sum_x[tp] += simd_shuffle_xor(sum_x[tp], 16u);
      }
    }

    const uint r_even = r_off + 2u * cell.x;
    const uint r_odd = r_even + 1u;
    const float sc_even = float(mat.row_scales[row0 + r_even]) * mat.code_scale;
    const float sc_odd = float(mat.row_scales[row0 + r_odd]) * mat.code_scale;
    UZU_UNROLL(full)
    for (uint tp = 0u; tp < PANELS; ++tp) {
      float2 v_even = (acc_even[tp] - mat.center * sum_x[tp]) * sc_even;
      float2 v_odd = (acc_odd[tp] - mat.center * sum_x[tp]) * sc_odd;
      uint t0 = tp * 8u + 2u * cell.y;
      if (t0 < tok_count) {
        store(t0, r_even, v_even.x);
        store(t0, r_odd, v_odd.x);
      }
      uint t1 = t0 + 1u;
      if (t1 < tok_count) {
        store(t1, r_even, v_even.y);
        store(t1, r_odd, v_odd.y);
      }
    }
  }
}
