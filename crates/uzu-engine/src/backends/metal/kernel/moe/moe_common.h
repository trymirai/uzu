#pragma once

#include <metal_simdgroup_matrix>
#include "../activation/activations.h"
#include "../common/cache_control.h"
#include "../common/defines.h"
#include "../common/dsl.h"
#include "../common/logit.h"
#include "../common/matmul.h"
#include "../common/sigmoid.h"
#include "../common/trellis_tail_biting.h"
#include "../generated/moe.h"
#include "../hadamard_transform/hadamard_transform.h"

using namespace metal;
using uzu::matmul::elements;
using uzu::matmul::lane_cell;
using uzu::matmul::MetalMatmul;
using uzu::moe::MoeExpertFormat;
using uzu::moe::MoeRoutingMode;
using uzu::moe::MoeTailBitingExpert;

// Widen two halves separately so the dot products accumulate in FP32.
template <typename W>
METAL_FUNC float dot_packet(BF16x8 a, W b) {
  return dot(float4(a.lo), float4(b.lo)) + dot(float4(a.hi), float4(b.hi));
}

METAL_FUNC float dot_packet(uint4 a, uint4 b) { return dot_packet(as_type<BF16x8>(a), as_type<BF16x8>(b)); }

// At 128 in BF16 each mantissa increment is exactly one.
METAL_FUNC BF16x8 unpack_u4_to_bf16_plus128(uint w) {
  const uint4 pairs = (uint4(w) >> uint4(0, 4, 8, 12)) & 0x000f000fu;
  const auto v = as_type<BF16x8>(pairs | 0x43004300u);
  return BF16x8(v.even, v.odd);
}

METAL_FUNC float sum_bf16x8(BF16x8 v) {
  float4 s = float4(v.lo) + float4(v.hi);
  return (s[0] + s[1]) + (s[2] + s[3]);
}

struct U4Input {
  uint4 packets[4];
  float sum;

  template <typename XPtr>
  static METAL_FUNC U4Input load(XPtr x) {
    U4Input input;
    input.sum = 0;
    UZU_UNROLL(full)
    for (uint i = 0; i < 4; ++i) {
      input.packets[i] = x[i];
      input.sum += sum_bf16x8(as_type<BF16x8>(input.packets[i]));
    }
    return input;
  }

  METAL_FUNC float dot(uint4 weights) const {
    float d = 0;
    UZU_UNROLL(full)
    for (uint i = 0; i < 4; ++i)
      d += dot_packet(as_type<BF16x8>(packets[i]), unpack_u4_to_bf16_plus128(weights[i]));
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

// Decode the low or high nibble of four bytes, in byte order. SIMD8 lanes
// split a row by parity. A tiled MXU row packs its two halves the same way.
METAL_FUNC ushort4 unpack_nibbles(uint word) {
  const uint2 pairs = uint2(word, word >> 8) & 0x000f000fu;
  return as_type<ushort4>(pairs).xzyw;
}

struct ExpertSlice {
  const device uint* w;
  const device uchar* scales;
  const device uchar* zp;
  uint in_dim, out_dim, groups, row_u32_stride;
  MoeExpertFormat expert_format;
  float global_scale;

  METAL_FUNC const device bfloat* affine_scales() const { return reinterpret_cast<const device bfloat*>(scales); }

  METAL_FUNC uint4 tiled_words(uint g, uint slices, uint row0, uint lane) const {
    const device uint* tile = w + size_t(g) * 8 * out_dim + row0 * (slices * 4);
    if (slices == 2)
      return load_cache_control<CachePolicy::BypassL1L2>(reinterpret_cast<const device uint4*>(tile) + lane);
    return uint4(load_cache_control<CachePolicy::BypassL1L2>(reinterpret_cast<const device uint2*>(tile) + lane), 0, 0);
  }

  METAL_FUNC half origin(uint g, uint row) const {
    if (expert_format == MoeExpertFormat::Nvfp4)
      return 0;
    uint z = zp[g * (out_dim / 2) + row / 2];
    return as_type<half>(ushort(0x6400u | ((z >> ((row % 2) * 4)) & 15u)));
  }

  METAL_FUNC float scale(uint g, uint row) const {
    return expert_format == MoeExpertFormat::Nvfp4 ? global_scale : float(affine_scales()[g * out_dim + row]);
  }

  METAL_FUNC half4 unpack_column(uint word, half zero, uint row, uint packet) const {
    const ushort4 codes = unpack_nibbles(word);
    if (expert_format == MoeExpertFormat::Nvfp4)
      return fp4(codes) * e4m3(scales[row * (in_dim / 16) + packet / 2]);
    return as_type<half4>(codes | ushort(0x6400u)) - zero;
  }

  METAL_FUNC F16x8 unpack_tile(uint word, half zero, uint row, uint packet) const {
    const uint4 pairs = (uint4(word) >> uint4(0, 4, 8, 12)) & 0x000f000fu;
    if (expert_format == MoeExpertFormat::MiraiM) {
      // MiraiM packs K and K+4 into one byte for INT8. The FP16 path
      // needs the four low nibbles first, then the four high nibbles.
      const auto v = as_type<F16x8>(pairs | 0x64006400u);
      return F16x8(v[0], v[4], v[1], v[5], v[2], v[6], v[3], v[7]) - zero;
    }
    const half scale = e4m3(scales[row * (in_dim / 16) + packet / 2]);
    return F16x8(fp4(as_type<ushort4>(pairs.xy)), fp4(as_type<ushort4>(pairs.zw))) * scale;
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
  const uint e = shared ? expert : expert - num_shared;
  const bool nvfp4 = format == MoeExpertFormat::Nvfp4;
  uint groups = div_ceil(in_dim, 64u);
  uint stride = in_dim / 8u;
  return ExpertSlice{
      reinterpret_cast<const device uint*>(weights) + size_t(e) * out_dim * stride,
      scales + size_t(e) * out_dim * (nvfp4 ? in_dim / 16 : 2 * groups),
      nvfp4 ? nullptr : zeros + size_t(e) * groups * (out_dim / 2),
      in_dim,
      out_dim,
      groups,
      stride,
      format,
      nvfp4 ? globals[e] : 1.0f
  };
}

struct TailBitingSlice {
  const device uint* codes;
  const device half* row_scales;
  uint in_dim, out_dim, tile_words, coarse_bits, fine_bits;
  float center, code_scale;

  METAL_FUNC const device uint* tile_row(uint row) const {
    return codes + size_t(row / 16u) * (in_dim / 16u) * tile_words;
  }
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

METAL_FUNC float4
mirai_s_down(threadgroup float* row, const device uint* signs, uint expert, uint model_dim, uint col, uint lane) {
  float4 v = *reinterpret_cast<threadgroup float4*>(row + lane * 4);
  v = hadamard::simdgroup_transform_vector(ushort(lane), v, 128u);
  return hadamard::apply_signs(v, signs + size_t(expert) * (model_dim / 32), col);
}

template <typename T>
METAL_FUNC void store_bf16(coherent(device) device bfloat* dst, T value) {
  constexpr uint n = sizeof(T) / sizeof(float);
  if constexpr (n == 1)
    *dst = bfloat(value);
  else
    *reinterpret_cast<coherent(device) device vec<bfloat, n>*>(dst) = vec<bfloat, n>(value);
}

// For sparse experts, reuse each weight load across one or two tokens.
template <CachePolicy CACHE, uint M, typename XPtr, typename Store>
METAL_FUNC void project_dot_rows(
    ExpertSlice mat,
    XPtr input,
    const thread uint (&base)[M],
    uint row_start,
    uint lane,
    Store store
) {
  if (mat.expert_format == MoeExpertFormat::Nvfp4) {
    // Four groups of eight lanes produce 16 rows together.
    const uint k_lane = lane % 8;
    const uint first = lane / 8;
    float4 sums[M] = {};
    for (uint k = k_lane; k < mat.row_u32_stride; k += 8) {
      BF16x8 a[M];
      UZU_UNROLL(full)
      for (uint t = 0; t < M; ++t)
        a[t] = as_type<BF16x8>(input[base[t] + k]);
      UZU_UNROLL(full)
      for (uint j = 0; j < 4; ++j) {
        const uint r = row_start + first + j * 4;
        const uint word = mat.w[r * mat.row_u32_stride + k];
        const half4 lo = mat.unpack_column(word, 0, r, k);
        const half4 hi = mat.unpack_column(word >> 4, 0, r, k);
        const F16x8 b(lo.x, hi.x, lo.y, hi.y, lo.z, hi.z, lo.w, hi.w);
        UZU_UNROLL(full)
        for (uint t = 0; t < M; ++t)
          sums[t][j] += dot_packet(a[t], b);
      }
    }
    UZU_UNROLL(full)
    for (uint t = 0; t < M; ++t) {
      UZU_UNROLL(full)
      for (uint step = 1; step < 8; step *= 2)
        sums[t] += simd_shuffle_xor(sums[t], step);
      if (k_lane == 0) {
        UZU_UNROLL(full)
        for (uint j = 0; j < 4; ++j)
          store(t, first + j * 4, sums[t][j] * mat.global_scale);
      }
    }
    return;
  }

  const auto weights = reinterpret_cast<const device uint4*>(mat.w);
  const uint stride = mat.row_u32_stride / 4;
  constexpr uint rows = M == 1 ? 4u : 2u;
  using Result = vec<float, rows>;

  // A short power-of-two row can share its SIMD group with independent rows.
  uint lanes = stride <= 32 && (stride & (stride - 1)) == 0 ? stride : 32u;
  uint groups = 32 / lanes, group = lane / lanes, k_lane = lane % lanes;
  if (group >= 16u)
    return;
  U4Input resident[M];
  if (stride == lanes) {
    UZU_UNROLL(full)
    for (uint t = 0; t < M; ++t)
      resident[t] = U4Input::load(input + base[t] + k_lane * 4);
  }
  UZU_UNROLL(disable)
  for (uint r = group; r < 16u; r += max(rows, groups)) {
    uint row = row_start + r;
    Result acc[M] = {};
    UZU_UNROLL(1)
    SPECIALIZED_STRIDED_FOR(uint, k, k_lane, 32u, stride) {
      uint4 w[rows];
      UZU_UNROLL(full)
      for (uint j = 0; j < rows; ++j) {
        if (j * groups >= rows)
          break;
        w[j] = load_cache_control<CACHE>(weights + (row + j * groups) * stride + k);
      }
      Result scale, zp;
      mat.dequant_params<rows>(k / 2, row - group % rows, scale, zp);
      UZU_UNROLL(full)
      for (uint t = 0; t < M; ++t) {
        U4Input in = stride == lanes ? resident[t] : U4Input::load(input + base[t] + k * 4);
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
            store(t, r + j * groups, v[j]);
        }
      }
    }
  }
}

// Each expert owns a batch-sized row of (token, slot) pairs. The work
// list follows the rows. A small batch needs one entry per active expert.
// Larger batches build their list in MoeGroupExperts. The counters
// allocate disjoint slots. Consumers wait for routing to finish before
// reading either list (dispatch boundary or pairs_ready).
struct RoutedPairs {
  coherent(device) device uint* routes;
  device atomic_uint* counts;
  uint batch, experts;
  device atomic_uint* chunks; // Null when MoeGroupExperts will build the list.

  METAL_FUNC void append(uint token, uint slot, uint expert) const {
    uint row = atomic_fetch_add_explicit(counts + expert, 1u, memory_order_relaxed);
    routes[expert * batch + row] = (token << 8) | slot;
    if (row == 0 && chunks) {
      uint index = atomic_fetch_add_explicit(chunks, 1u, memory_order_relaxed);
      routes[experts * batch + index] = expert;
    }
  }
};

// One token's shared slots precede the top-K routed slots. The two
// ranges can be written independently, including by different SIMD groups.
struct ExpertSlots {
  coherent(device) device uint* ids;
  coherent(device) device float* scores;
  uint shared;

  METAL_FUNC void set(uint slot, uint expert, float score) const {
    ids[slot] = expert;
    scores[slot] = score;
  }

  METAL_FUNC void route_shared(
      const device uint4* x,
      const device bfloat* gate_weights,
      uint model_dim,
      bool gated,
      uint lane
  ) const {
    float score = 1;
    if (gated) {
      auto gate = reinterpret_cast<const device uint4*>(gate_weights);
      float sum = 0;
      UZU_UNROLL(2)
      for (uint k = lane; k < model_dim / 8; k += METAL_SIMD_SIZE)
        sum += dot_packet(x[k], gate[k]);
      score = sigmoid(simd_sum(sum));
    }
    SPECIALIZED_STRIDED_FOR(uint, s, lane, 32u, shared)
    set(s, s, score);
  }
};

// Reserve -INFINITY for padding and consumed entries. A real expert with
// a -INFINITY bias must still have a distinct ID if it fills a zero-weight slot.
METAL_FUNC float router_key(float score) { return fmax(score, -numeric_limits<float>::max()); }

template <uint REGS>
METAL_FUNC Logit take_best(thread float (&held)[REGS], uint lane) {
  // Separate the maximum from the tie break. This keeps a long scan
  // of candidate scores independent of the running index.
  float value = -INFINITY;
  UZU_UNROLL(full)
  for (uint i = 0; i < REGS; ++i)
    value = max(value, held[i]);
  value = simd_max(value);
  uint index = UINT_MAX;
  UZU_UNROLL(full)
  for (uint i = 0; i < REGS; ++i)
    index = value == held[i] ? min(index, i * 32 + lane) : index;
  Logit winner{value, simd_min(index)};
  UZU_UNROLL(full)
  for (uint i = 0; i < REGS; ++i)
    held[i] = i * 32 + lane == winner.index ? -INFINITY : held[i];
  return winner;
}

// Router tiles write independent K splits. Read and combine a logit
// once in the selecting SIMD group, directly into its top-K registers.
struct RouterLogits {
  coherent(device) device float* row;
  uint parts = 1;
  uint stride = 0;

  METAL_FUNC float get(uint e) const {
    float sum = row[e];
    UZU_UNROLL(4)
    for (uint part = 1; part < parts; ++part)
      sum += row[part * stride + e];
    return sum;
  }
};

struct MoeRouter {
  uint num_routed, num_routed_active;
  MoeRoutingMode mode;
  float weight_scale;
  const device float* expert_bias;

  METAL_FUNC float key(float logit, uint e) const {
    if (mode == MoeRoutingMode::Softmax)
      return router_key(logit);
    const float score = sigmoid(logit);
    if (mode == MoeRoutingMode::SigmoidBiasGating || mode == MoeRoutingMode::SigmoidBiasBoth)
      return router_key(score + expert_bias[e]);
    return score;
  }

  template <uint REGS, typename RecordFn>
  METAL_FUNC void route_token_reg(RouterLogits logits, uint lane, RecordFn record_winner) const {
    float held[REGS];
    UZU_UNROLL(full)
    for (uint i = 0; i < REGS; ++i) {
      uint e = i * 32 + lane;
      held[i] = e < num_routed ? key(logits.get(e), e) : -INFINITY;
    }

    for (uint rank = 0; rank < num_routed_active; ++rank) {
      Logit winner = take_best(held, lane);
      record_winner(rank, winner);
    }
  }

  // Keep up to 512 experts in registers. Larger routers scan logits in place.
  template <typename RecordPair>
  METAL_FUNC void select(RouterLogits logits, ExpertSlots slots, uint lane, RecordPair record_pair) const {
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
        float logit = lane == 0 ? logits.get(winner.index) : 0.0f;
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
        float weight = to_weight(winner.index, winner.value, max_score);
        slots.set(slots.shared + rank, slots.shared + winner.index, weight);
        weight_sum += weight;
        record_pair(slots.shared + rank, winner.index);
      }
    };

    if (num_routed <= 256) {
      route_token_reg<8>(logits, lane, record_winner);
    } else if (num_routed <= 512) {
      route_token_reg<16>(logits, lane, record_winner);
    } else {
      // Fold splits once before reusing the first row as the removal mask.
      for (uint e = lane; e < num_routed; e += 32)
        logits.row[e] = router_key(logits.get(e));
      logits.parts = 1;
      simdgroup_barrier(mem_flags::mem_device);
      for (uint rank = 0; rank < num_routed_active; ++rank) {
        Logit best = Logit::LOWEST;
        for (uint e = lane; e < num_routed; e += 32) {
          float logit = logits.row[e];
          float score = logit == -INFINITY ? -INFINITY : key(logit, e);
          best = score > best.value ? Logit{score, e} : best;
        }
        Logit winner = SimdReduceMaxLogit::simd_reduce(best);
        record_winner(rank, winner);
        if (lane == 0)
          logits.row[winner.index] = -INFINITY;
        simdgroup_barrier(mem_flags::mem_device);
      }
    }

    if (num_routed_active <= 32) {
      float top_score = simd_broadcast_first(winner_key);
      float weight = lane < num_routed_active ? to_weight(winner_id, winner_key, top_score) : 0.0f;
      float denom = simd_sum(weight) + (mode == MoeRoutingMode::Softmax ? 0.0f : 1e-6f);
      if (lane < num_routed_active) {
        slots.set(slots.shared + lane, slots.shared + winner_id, (weight / denom) * weight_scale);
        record_pair(slots.shared + lane, winner_id);
      }
    } else {
      simdgroup_barrier(mem_flags::mem_device);
      float denom = simd_broadcast_first(weight_sum) + (mode == MoeRoutingMode::Softmax ? 0.0f : 1e-6f);
      float scale = weight_scale / denom;
      for (uint slot = lane; slot < num_routed_active; slot += 32)
        slots.scores[slots.shared + slot] *= scale;
    }
  }
};

template <uint SIDE>
using Tile = float __attribute__((ext_vector_type(SIDE * SIDE / 32)));

struct WorkChunk {
  uint expert, block_idx, pair_start, chunk_m;
  // A list starts at pairs[pair_start]. Consecutive tokens for one slot
  // (shared experts or a single routed token) encode the first pair inline.
  const coherent(device) device uint* pairs = nullptr;
  bool first_chunk = true;

  // Atomic insertion can change which tokens land in a short final chunk.
  // Only switch from matrix to dot products if the whole expert is sparse.
  METAL_FUNC bool sparse() const { return first_chunk && chunk_m <= 2; }

  METAL_FUNC uint2 token_slot(uint i) const {
    uint pair = pairs ? pairs[pair_start + i] : pair_start + (i << 8);
    return uint2(pair >> 8, pair & 0xffu);
  }
};

// Sparse experts have one or two tokens. Reuse their (token, slot) pairs
// for the input addresses and the destination of the shared weight load.
template <typename InputRow, typename Store, typename Project>
METAL_FUNC void project_pairs(WorkChunk w, uint stride, InputRow input_row, Store store, Project project) {
  const uint2 a = w.token_slot(0);
  const uint first = input_row(a) * stride;
  if (w.chunk_m == 1) {
    const uint offsets[] = {first};
    project(offsets, [&](uint, uint col, float v) { store(0, a, col, v); });
  } else {
    const uint2 b = w.token_slot(1);
    const uint offsets[] = {first, input_row(b) * stride};
    project(offsets, [&](uint t, uint col, float v) { store(t, t ? b : a, col, v); });
  }
}

// Project up to 8 tokens onto 16 output channels. Choose by expert size
// so work-list order cannot change the math for a partial last panel.
template <CachePolicy CACHE = CachePolicy::BypassL1L2, typename XPtr, typename InputRow, typename Store>
METAL_FUNC void project_simd8(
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
  if (w.sparse()) {
    return project_pairs(w, mat.row_u32_stride, input_row, store, [&](const thread auto& offsets, auto emit) {
      project_dot_rows<CACHE>(mat, input, offsets, row0, lane, emit);
    });
  }
  const ushort2 cell = lane_cell(lane);
  const uint2 pair = w.token_slot(tok0 + min(uint(cell.x), tok_count - 1));
  const auto x = input + input_row(pair) * mat.row_u32_stride;
  uzu::matmul::Simd8Tile<1> result{cell};
  auto load_input = [&](uint, uint packet) { return x[packet]; };
  auto accumulate_group = [&](uint g, uint slices) {
    half origin[2][2];
    float2 scale[2];
    UZU_UNROLL(full)
    for (uint r = 0; r < 2; ++r) {
      uint row = row0 + r * 8 + cell.y * 2;
      origin[r][0] = mat.origin(g, row);
      origin[r][1] = mat.origin(g, row + 1);
      scale[r] = float2(mat.scale(g, row), mat.scale(g, row + 1));
    }
    auto weight = [&](uint r, uint i, uint packet) {
      uint row = row0 + r * 8 + cell.y * 2 + i;
      uint word = mat.w[row * mat.row_u32_stride + packet];
      return mat.unpack_column(word >> (cell.x % 2 * 4), origin[r][i], row, packet);
    };
    result.accumulate<true>(g, slices, scale, load_input, weight);
  };
  UZU_UNROLL(1)
  for (uint g = 0; g < mat.in_dim / 64; ++g)
    accumulate_group(g, 2);
  if (mat.in_dim % 64)
    accumulate_group(mat.in_dim / 64, 1);
  result.store(tok_count, [&](uint t, uint col, float2 v) { store(t, pair, col, v); });
}

template <typename X, typename W>
METAL_FUNC void router_mma(X x, W w, uint pkt0, uint panels, uint lane, thread Tile<8> sums[2]) {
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

// One tile of router logits. Both paths use the same 256-column weight
// stripes. Staged K splits reduce in the threadgroup, mega splits publish
// a tile per part for the selecting SIMD group.
template <uint SIDE>
struct RouterTile {
  uint model, experts, row, token, live;
  Tile<SIDE> sums[2] = {};

  METAL_FUNC uint panels() const { return live > SIDE ? 2 : 1; }

  METAL_FUNC void project(
      const device uint4* input,
      const device uint4* weights,
      uint part,
      uint parts,
      uint lane
  ) thread {
    constexpr uint columns = 4 * SIDE;
    uint blocks = div_ceil(model, columns);
    for (uint block = part; block < blocks; block += parts) {
      uint k = block * columns, stripe = k / 256;
      uint packets = stripe_columns(model, stripe) / 8;
      auto w = [&](uint r, uint pkt) {
        uint expert = min(row + r, experts - 1);
        auto ptr = weights + stripe * 32 * experts + expert * packets;
        return model % 256 == 0 || pkt < packets ? load_cache_control<CachePolicy::BypassL1L2>(ptr + pkt) : uint4(0);
      };
      auto x = [&](uint t, uint pkt) {
        uint tok = token + min(t, live - 1);
        return model % 256 == 0 || pkt < packets ? input[tok * (model / 8) + stripe * 32 + pkt] : uint4(0);
      };
      router_mma(x, w, (k % 256) / 8 + lane_cell(lane).y, panels(), lane, sums);
    }
  }

  template <typename Output>
  METAL_FUNC void store(Output logits, const device bfloat* bias, uint lane) const {
    const ushort2 cell = lane_cell(lane);
    constexpr uint span = SIDE / 4;
    UZU_UNROLL(full)
    for (uint p = 0; p < panels(); ++p) {
      UZU_UNROLL(full)
      for (uint i = 0; i < SIDE * SIDE / 32; ++i) {
        uint t = p * SIDE + cell.x + (i / span) * 8;
        uint expert = row + cell.y * span + i % span;
        if (t < live && expert < experts)
          logits[(token + t) * experts + expert] = sums[p][i] + (bias ? float(bias[expert]) : 0.0f);
      }
    }
  }
};

// Map each MXU half-panel to its source row in packets. Pad the
// bottom of a ragged panel by reading its last live token again.
template <uint PANELS>
struct MxuRows {
  ushort2 cell;
  uint base[PANELS][2];

  METAL_FUNC uint token(uint p, uint h) const { return p * 16 + h * 8 + cell.x; }

  template <typename InputRow>
  METAL_FUNC void load(WorkChunk w, uint stride, uint halves, InputRow input_row) thread {
    UZU_UNROLL(full)
    for (uint h = 0; h < 2; ++h) {
      if (h >= halves)
        break;
      UZU_UNROLL(full)
      for (uint p = 0; p < PANELS; ++p) {
        uint2 pair = w.token_slot(min(token(p, h), w.chunk_m - 1));
        base[p][h] = input_row(pair) * stride;
      }
    }
  }
};

// Each SIMDgroup projects 16 channels for one or two panels of up to 16 tokens.
// The persistent kernel passes a specialized batch size. Staged work may
// fill the whole panel, so it defaults to the full matrix path.
template <uint PANELS, bool NARROW = false, typename XPtr, typename InputRow, typename Store>
METAL_FUNC void project_nax(
    WorkChunk w,
    ExpertSlice mat,
    XPtr input,
    uint row0,
    uint lane,
    InputRow input_row,
    Store store,
    uint batch = PANELS * 16,
    bool stream_scales = false
) {
  ushort2 cell = lane_cell(lane);
  const bool single = batch == 1;
  const bool half_m = NARROW || batch <= 8;
  const uint token_halves = half_m ? 1u : 2u;
  const uint weight_rows[2] = {row0 + cell.x, row0 + cell.x + 8u};
  MxuRows<PANELS> rows{cell};
  rows.load(w, mat.row_u32_stride, token_halves, input_row);

  Tile<16> sums[PANELS] = {};
  float2 partial = 0.0f;

  auto accumulate_group = [&](uint g, uint slices) {
    uint4 words = mat.tiled_words(g, slices, row0, lane);
    half origin[2];
    UZU_UNROLL(full)
    for (uint h = 0; h < 2; ++h)
      origin[h] = mat.origin(g, weight_rows[h]);
    F16x8 b0[2], b1[2];
    UZU_UNROLL(full)
    for (uint k = 0; k < slices; ++k) {
      b0[k] = mat.unpack_tile(words[k * 2], origin[0], weight_rows[0], g * 8 + k * 4 + cell.y);
      b1[k] = mat.unpack_tile(words[k * 2 + 1], origin[1], weight_rows[1], g * 8 + k * 4 + cell.y);
    }
    // A single token uses the same packed weights, but only needs
    // a dot product for each row. Four lanes split its K dimension.
    if (single) {
      float2 sum = 0.0f;
      UZU_UNROLL(full)
      for (uint k = 0; k < slices; ++k) {
        auto a = as_type<BF16x8>(input[rows.base[0][0] + g * 8 + k * 4 + cell.y]);
        sum.x += dot_packet(a, b0[k]);
        sum.y += dot_packet(a, b1[k]);
      }
      partial = fma(sum, float2(mat.scale(g, weight_rows[0]), mat.scale(g, weight_rows[1])), partial);
      return;
    }
    float4 scale(mat.global_scale);
    if (mat.expert_format != MoeExpertFormat::Nvfp4) {
      const auto p = reinterpret_cast<const device bfloat4*>(mat.affine_scales() + g * mat.out_dim + row0 + cell.y * 4);
      if (stream_scales) {
        scale = float4(load_cache_control<CachePolicy::BypassL1L2>(p));
      } else if (half_m) {
        // Lanes with the same cell.y share four scales. Keep lane bits
        // 0 and 3 to select the same column in row zero.
        const uint2 packed = cell.x == 0 ? as_type<uint2>(*p) : uint2(0);
        scale = float4(as_type<bfloat4>(simd_shuffle(packed, ushort(lane & 9u))));
      } else {
        scale = float4(*p);
      }
    }
    UZU_UNROLL(full)
    for (uint p = 0; p < PANELS; ++p) {
      BF16x8 a0[2], a1[2];
      UZU_UNROLL(full)
      for (uint k = 0; k < slices; ++k) {
        uint pkt = g * 8 + k * 4 + cell.y;
        a0[k] = as_type<BF16x8>(input[rows.base[p][0] + pkt]);
        // Reuse the other half of the same packet for the unused MXU rows.
        a1[k] = half_m ? BF16x8(a0[k].hi, a0[k].lo) : as_type<BF16x8>(input[rows.base[p][1] + pkt]);
      }
      Tile<16> product = {};
      UZU_UNROLL(full)
      for (uint k = 0; k < slices; ++k) {
        const F16x8 lo(b0[k].lo, b1[k].lo), hi(b0[k].hi, b1[k].hi);
        if constexpr (NARROW) {
          product.lo = fgemm8x16x16(a0[k].lo, lo, product.lo);
          product.lo = fgemm8x16x16(a0[k].hi, hi, product.lo);
        } else {
          product = fgemm16x16x16(BF16x8(a0[k].lo, a1[k].lo), lo, product);
          product = fgemm16x16x16(BF16x8(a0[k].hi, a1[k].hi), hi, product);
        }
      }
      sums[p].lo = fma(scale, product.lo, sums[p].lo);
      if (!half_m)
        sums[p].hi = fma(scale, product.hi, sums[p].hi);
    }
  };
  // Only unroll a single wide panel. Two panels already double the live accumulators.
  constexpr uint UNROLL = !NARROW && PANELS == 1 ? 2 : 1;
  UZU_UNROLL(UNROLL)
  for (uint g = 0; g < mat.in_dim / 64; ++g)
    accumulate_group(g, 2);
  if (mat.in_dim % 64)
    accumulate_group(mat.in_dim / 64, 1);
  if (single) {
    // Bits 0 and 3 select the K slice within a row (lane_cell.y).
    partial += simd_shuffle_xor(partial, 1u);
    partial += simd_shuffle_xor(partial, 8u);
    if (cell.y == 0) {
      store(0, cell.x, partial.x);
      store(0, cell.x + 8, partial.y);
    }
    return;
  }

  UZU_UNROLL(full)
  for (uint p = 0; p < PANELS; ++p) {
    UZU_UNROLL(full)
    for (uint h = 0; h < token_halves; ++h) {
      uint i = rows.token(p, h);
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

// One SIMD group stores a 128-channel MiraiS input or hidden block.
// In a persistent dispatch another threadgroup can read both buffers.
METAL_FUNC void store_mirai_s_group(
    float4 v,
    coherent(device) device void* output,
    coherent(device) device float2* scales,
    size_t group,
    uint lane,
    bool int8
) {
  const size_t i = group * METAL_SIMD_SIZE + lane;
  if (int8) {
    const auto q = quantize_simd_group<4>(v);
    reinterpret_cast<coherent(device) device vec<int8_t, 4>*>(output)[i] = q.q;
    if (lane == 0)
      scales[group] = q.scale;
  } else {
    reinterpret_cast<coherent(device) device bfloat4*>(output)[i] = bfloat4(v);
  }
}

METAL_FUNC void prepare_mirai_s_group(
    const device bfloat4* input,
    const device uint* signs,
    coherent(device) device uchar* output,
    coherent(device) device float2* scales,
    uint model_dim,
    uint group,
    uint lane,
    bool int8
) {
  const uint col = group % (model_dim / 128) * 128 + lane * 4;
  auto v = hadamard::apply_signs(float4(input[group * METAL_SIMD_SIZE + lane]), signs, col);
  v = hadamard::simdgroup_transform_vector(ushort(lane), v, 128u);
  store_mirai_s_group(v, output, scales, group, lane, int8);
}

// Shared dual-issue K-loop for MiraiS tail-biting tiles: dual-issues t0 & t1 via Coarse8/10/12Pair or Fine3Pair,
// streaming one K-phase at a time so right weights stay in 2 regs and overlap integer decode with NAX igemm.
template <CachePolicy CACHE = CachePolicy::BypassL1L2, typename OnGroupStart, typename OnPair, typename OnGroupEnd>
METAL_FUNC void for_each_tail_biting_k_group(
    TailBitingSlice mat,
    const device uint* tile_row,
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

  // Coarse8Pair loads one contiguous uint2 per lane. Keep strided words in L1.
  auto load_u1 = [&](const device uint* p) -> uint { return *p; };
  auto load_u2 = [&](const device uint* p) -> uint2 {
    return load_cache_control<CACHE>(reinterpret_cast<const device uint2*>(p));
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

// Accumulate products of the decoded bytes, then subtract the center once per row.
template <uint R_TILES, uint M, typename XPtr, typename Emit>
METAL_FUNC void project_mirai_s_dot(
    TailBitingSlice mat,
    XPtr input,
    const thread uint (&base)[M],
    uint row0,
    uint lane,
    Emit emit
) {
  ushort2 cell = lane_cell(lane);
  float sum_x[M] = {};
  UZU_UNROLL(1)
  for (uint r_tile = 0; r_tile < R_TILES; ++r_tile) {
    const uint r_off = r_tile * 16u;
    const device uint* tile_row = mat.tile_row(row0 + r_off);
    float2 acc[M] = {};

    for_each_tail_biting_k_group(
        mat,
        tile_row,
        lane,
        [] {},
        [&](auto pair, uint k_u4) {
          UZU_UNROLL(full)
          for (uint half_k = 0; half_k < 2u; ++half_k) {
            BF16x8 a[M];
            UZU_UNROLL(full)
            for (uint t = 0; t < M; ++t) {
              a[t] = as_type<BF16x8>(input[base[t] + (k_u4 + cell.y) * 2u + half_k]);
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
                // Routing can swap the two tokens. A dot product can round
                // differently in each position, so use the same FMAs for both.
                for (uint d = 0; d < 4; ++d)
                  acc[t] = fma(float2(x4[d]), float2(w0[d], w1[d]), acc[t]);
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
    CachePolicy CACHE,
    uint R_TILES = 2,
    typename XPtr,
    typename ScalesPtr,
    typename InputRow,
    typename Store>
METAL_FUNC void project_mirai_s_nax_int8(
    WorkChunk w,
    TailBitingSlice mat,
    XPtr q_input_u4,
    ScalesPtr q_scales,
    uint row0,
    uint lane,
    InputRow input_row,
    Store store
) {
  ushort2 cell = lane_cell(lane);
  constexpr uint HALVES = NARROW ? 1u : 2u;
  using Product = metal::conditional_t<NARROW, I32x4, I32x8>;
  const bool even = cell.y < 2;
  const uint col = (cell.y & 1) * 8 + (even ? 0 : 4);
  MxuRows<PANELS> rows{cell};
  rows.load(w, mat.in_dim / 16, HALVES, input_row);
  UZU_UNROLL(1)
  for (uint r = 0; r < R_TILES; ++r) {
    float4 sums[PANELS][HALVES] = {};
    Product prod[PANELS];
    for_each_tail_biting_k_group<CACHE>(
        mat,
        mat.tile_row(row0 + r * 16),
        lane,
        [&] {
          UZU_UNROLL(full)
          for (uint p = 0; p < PANELS; ++p)
            prod[p] = Product(0);
        },
        [&](auto pair, uint k) {
          uint4 a[PANELS][HALVES];
          UZU_UNROLL(full)
          for (uint p = 0; p < PANELS; ++p) {
            UZU_UNROLL(full)
            for (uint h = 0; h < HALVES; ++h)
              a[p][h] = q_input_u4[rows.base[p][h] + k + cell.y];
          }
          UZU_UNROLL(full)
          for (uint i = 0; i < 4; ++i) {
            const uint2 b = pair.decode_phase(i);
            UZU_UNROLL(full)
            for (uint p = 0; p < PANELS; ++p) {
              if constexpr (NARROW)
                prod[p] = igemm8x16x16<true, false>(a[p][0][i], b, prod[p]);
              else
                prod[p] = igemm16x16x16<true, false>(uint2(a[p][0][i], a[p][1][i]), b, prod[p]);
            }
          }
        },
        [&](uint g) {
          UZU_UNROLL(full)
          for (uint p = 0; p < PANELS; ++p) {
            auto add = [&](uint h, int4 v) {
              const float2 scale = q_scales[rows.base[p][h] / 8 + g];
              sums[p][h] = fma(scale.x, fma(mat.center, scale.y, float4(v)), sums[p][h]);
            };
            if constexpr (NARROW) {
              add(0, prod[p]);
            } else {
              add(0, prod[p].lo);
              add(1, prod[p].hi);
            }
          }
        }
    );

    const uint offset = r * 16 + col;
    const float4 scale =
        float4(*reinterpret_cast<const device half4*>(mat.row_scales + row0 + offset)) * mat.code_scale;
    UZU_UNROLL(full)
    for (uint p = 0; p < PANELS; ++p) {
      UZU_UNROLL(full)
      for (uint h = 0; h < HALVES; ++h) {
        float4 v = sums[p][h];
        float4 peer = simd_shuffle_xor(v, 8);
        float4 ordered = even ? float4(v.x, peer.x, v.y, peer.y) : float4(peer.z, v.z, peer.w, v.w);
        uint i = rows.token(p, h);
        if (i < w.chunk_m)
          store(i, offset, ordered * scale);
      }
    }
  }
}

// A token pair can share one trellis decode. For more tokens, decode each
// weight tile once and reuse it across the 8x8 matrix products.
template <uint R_TILES = 2, uint PANELS = 1, typename XPtr, typename InputRow, typename Store>
METAL_FUNC void project_mirai_s_simd(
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
  if (w.sparse()) {
    return project_pairs(w, mat.in_dim / 8u, input_row, store, [&](const thread auto& offsets, auto emit) {
      project_mirai_s_dot<R_TILES>(mat, input, offsets, row0, lane, emit);
    });
  }

  ushort2 cell = lane_cell(lane);
  const uint in_stride = mat.in_dim / 8u;
  const bool odd_k = (cell.x & 1u) != 0u;

  uint in_base[PANELS][2];
  UZU_UNROLL(full)
  for (uint tp = 0u; tp < PANELS; ++tp) {
    UZU_UNROLL(full)
    for (uint s = 0u; s < 2u; ++s) {
      uint ti = tok0 + min(tp * 8u + cell.y * 2u + s, tok_count - 1u);
      in_base[tp][s] = input_row(w.token_slot(ti)) * in_stride + cell.x;
    }
  }

  float2 sum_x[PANELS] = {};
  UZU_UNROLL(1)
  for (uint r_tile = 0u; r_tile < R_TILES; ++r_tile) {
    const uint r_off = r_tile * 16u;
    const device uint* tile_row = mat.tile_row(row0 + r_off);
    Tile<8> acc_even[PANELS] = {};
    Tile<8> acc_odd[PANELS] = {};

    for_each_tail_biting_k_group(
        mat,
        tile_row,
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
            elements(a_e0) = half2(w0.x, w0.y);
            elements(a_e1) = half2(w0.z, w0.w);
            elements(a_o0) = half2(w1.x, w1.y);
            elements(a_o1) = half2(w1.z, w1.w);
            UZU_UNROLL(full)
            for (uint tp = 0u; tp < PANELS; ++tp) {
              half4 x0 = phase < 2u ? h0_lo[tp] : h0_hi[tp];
              half4 x1 = phase < 2u ? h1_lo[tp] : h1_hi[tp];
              uint idx = (phase & 1u) * 2u;
              simdgroup_half8x8 b0, b1;
              elements(b0) = half2(x0[idx], x1[idx]);
              elements(b1) = half2(x0[idx + 1u], x1[idx + 1u]);
              simdgroup_float8x8 out_e, out_o;
              elements(out_e) = acc_even[tp];
              elements(out_o) = acc_odd[tp];
              simdgroup_multiply_accumulate(out_e, a_e0, b0, out_e);
              simdgroup_multiply_accumulate(out_e, a_e1, b1, out_e);
              simdgroup_multiply_accumulate(out_o, a_o0, b0, out_o);
              simdgroup_multiply_accumulate(out_o, a_o1, b1, out_o);
              acc_even[tp] = elements(out_e);
              acc_odd[tp] = elements(out_o);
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
        const auto pair = w.token_slot(tok0 + t0);
        store(t0, pair, r_even, v_even.x);
        store(t0, pair, r_odd, v_odd.x);
      }
      uint t1 = t0 + 1u;
      if (t1 < tok_count) {
        const auto pair = w.token_slot(tok0 + t1);
        store(t1, pair, r_even, v_even.y);
        store(t1, pair, r_odd, v_odd.y);
      }
    }
  }
}
