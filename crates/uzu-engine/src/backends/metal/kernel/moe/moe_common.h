#pragma once

#include <metal_simdgroup_matrix>
#include "../activation/activations.h"
#include "../common/cache_control.h"
#include "../common/defines.h"
#include "../common/dsl.h"
#include "../common/logit.h"
#include "../common/nax.h"
#include "../common/sigmoid.h"
#include "../generated/moe.h"
#include "../hadamard_transform/hadamard_transform.h"

using namespace metal;
using uzu::moe::MoeExpertFormat;
using uzu::moe::MoeRoutingMode;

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
    u *= float(w.up_output_signs[col]);
    g *= float(w.up_output_signs[hidden_dim + col]);
  }
  float h = activation.apply(u, g);
  if (format == MoeExpertFormat::MiraiM) {
    h *= float(w.down_input_signs[col]);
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

METAL_FUNC bfloat down_output(float v, MoeExpertFormat format, const device int* signs, uint col, uint lane) {
  if (format == MoeExpertFormat::MiraiM) {
    hadamard::simdgroup_transform<1, 32>(ushort(lane), &v);
    v *= float(signs[col]);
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

  // `allowed`, when given, holds one bit per expert (bit `e % 32` of word `e / 32`): the others are never selected.
  template <uint REGS, typename RecordFn>
  METAL_FUNC void route_token_reg(
      device atomic_float* routed_logits,
      bool bias_gating,
      uint lane,
      RecordFn record_winner,
      const threadgroup uint* allowed = nullptr
  ) const {
    float held[REGS];
    UZU_UNROLL(full)
    for (uint i = 0; i < REGS; ++i) {
      uint e = i * 32 + lane;
      bool present = e < num_routed && (allowed == nullptr || ((allowed[i] >> lane) & 1u) != 0u);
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
  // `allowed` (see `route_token_reg`) is only supported with <= 256 routed experts.
  template <typename RecordPair>
  METAL_FUNC void select(
      device atomic_float* routed_logits,
      coherent(device) device uint* ids,
      coherent(device) device float* scores,
      uint lane,
      RecordPair record_pair,
      const threadgroup uint* allowed = nullptr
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
      route_token_reg<8>(routed_logits, bias_gating, lane, record_winner, allowed);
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

// Each SIMDgroup multiplies 16 output rows by 16 or 32 tokens using NAX fgemm16x16x16.
template <uint PANELS, typename PairsPtr, typename XPtr, typename InputRow, typename Store>
METAL_FUNC void project_nax(
    PairsPtr grouped_pairs,
    WorkChunk w,
    ExpertSlice mat,
    XPtr input,
    uint row0,
    uint lane,
    InputRow input_row,
    Store store
) {
  ushort2 cell = lane_cell(lane);
  auto token_row = [&](uint p, uint h) { return p * 16 + cell.x + h * 8; };
  uint input_bases[PANELS][2], weight_rows[2];
  UZU_UNROLL(full)
  for (uint h = 0; h < 2; ++h) {
    weight_rows[h] = row0 + cell.x + h * 8;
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
    float4 scale =
        mat.expert_format == MoeExpertFormat::Nvfp4
            ? float4(mat.global_scale)
            : float4(
                  *reinterpret_cast<const device bfloat4*>(mat.affine_scales() + g * mat.out_dim + row0 + cell.y * 4)
              );
    UZU_UNROLL(full)
    for (uint p = 0; p < PANELS; ++p) {
      BF16x8 a0[2], a1[2];
      UZU_UNROLL(full)
      for (uint k = 0; k < slices; ++k) {
        uint pkt = g * 8 + k * 4 + cell.y;
        a0[k] = as_type<BF16x8>(input[input_bases[p][0] + pkt]);
        a1[k] = as_type<BF16x8>(input[input_bases[p][1] + pkt]);
      }
      Tile<16> product = {};
      UZU_UNROLL(full)
      for (uint k = 0; k < slices; ++k) {
        product = fgemm16x16x16(BF16x8(a0[k].lo, a1[k].lo), F16x8(b0[k].lo, b1[k].lo), product);
        product = fgemm16x16x16(BF16x8(a0[k].hi, a1[k].hi), F16x8(b0[k].hi, b1[k].hi), product);
      }
      sums[p].lo = fma(scale, product.lo, sums[p].lo);
      sums[p].hi = fma(scale, product.hi, sums[p].hi);
    }
  };
  if constexpr (PANELS == 1) {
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
    for (uint h = 0; h < 2; ++h) {
      uint i = token_row(p, h);
      if (i < w.chunk_m)
        store(i, cell.y * 4, h ? sums[p].hi : sums[p].lo);
    }
  }
}
