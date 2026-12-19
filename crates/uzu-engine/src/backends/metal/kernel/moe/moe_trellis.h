#pragma once

#include "../generated/trellis_open.h"
#include "../matmul/gemm/common/quantized/trellis_open.h"
#include "moe_common.h"

using namespace metal;
using uzu::trellis_open::OpenTrellisCodebook;
namespace open_trellis = uzu::gemm::trellis::open;

// Trellis biased weights (0..111) shifted by +128 fit exactly in BF16 via `| 0x43004300u`.
constant constexpr float TRELLIS_MXU_LEVEL_OFFSET = 128.0f;

// Trellis activations are stored with columns 1 and 2 of every four swapped, matching TrellisSlice::levels.
METAL_FUNC uint trellis_store_permuted(uint lane) { return (lane & ~3u) | ((lane & 1u) << 1) | ((lane >> 1) & 1u); }

// One expert's trellis codes (V2, vector_width=2, no restarts):
//   W = row_scale * (codebook.scale * level + offsets[k % 4])
// The projections multiply biased weights (level + WEIGHT_BIAS) and apply the bias correction once per output:
//   dot(bias - level_offset, column_sums[input_row]),  bias = offsets / scale - WEIGHT_BIAS.
struct TrellisSlice {
  using Words = uint __attribute__((ext_vector_type(8)));
  const device uint* words_ptr;
  const device float* row_scales;
  const coherent(device) device float4* column_sums;
  float codebook_scale;
  float4 bias;
  uint transition_bits, in_dim, row_bytes, row_u32_stride, last_word;

  // Aligned 32-bit window cursor for one row: stepping g -> g + 1 decreases word_idx by T while bit_off stays constant!
  struct Cursor {
    uint word0;
    uint word1;
    uint bit_off;
  };

  METAL_FUNC Cursor group_cursor(uint row0, uint lane) const {
    ushort2 cell = lane_cell(lane);
    uint col0_bytes = ((in_dim / 2u - cell.y * 8u - 8u) * transition_bits) >> 3u;
    uint byte0 = (row0 + cell.x) * row_bytes + col0_bytes;
    uint byte1 = byte0 + 8u * row_bytes;
    return Cursor{byte0 >> 2u, byte1 >> 2u, (byte0 & 3u) * 8u};
  }

  // Extract 44-bit window for T == 4 (100% in bounds: even rows have a next row, odd rows start at byte - 2).
  METAL_FUNC uint2 load_t4(uint word_idx, uint bit_off) const {
    uint r0 = words_ptr[word_idx];
    uint r1 = words_ptr[word_idx + 1u];
    uint w0 = bit_off ? ((r0 >> 16u) | (r1 << 16u)) : r0;
    return uint2(w0, r1 >> bit_off);
  }

  // Decode half a 16-column window for T == 4: half == 0 -> columns 0..7 (states 7..4), half == 1 -> 8..15
  // (states 3..0).
  static METAL_FUNC uint2 decode_t4_half(uint2 raw, uint half_idx) {
    if (half_idx == 0u) {
      uint s7 = ((raw.x >> 28u) | (raw.y << 4u)) & 0xFFFFu;
      uint s6 = ((raw.x >> 24u) | (raw.y << 8u)) & 0xFFFFu;
      uint s5 = ((raw.x >> 20u) | (raw.y << 12u)) & 0xFFFFu;
      uint s4 = (raw.x >> 16u) & 0xFFFFu;
      return uint2(open_trellis::state_pair_weights(s7, s6), open_trellis::state_pair_weights(s5, s4));
    }
    uint s3 = (raw.x >> 12u) & 0xFFFFu;
    uint s2 = (raw.x >> 8u) & 0xFFFFu;
    uint s1 = (raw.x >> 4u) & 0xFFFFu;
    uint s0 = raw.x & 0xFFFFu;
    return uint2(open_trellis::state_pair_weights(s3, s2), open_trellis::state_pair_weights(s1, s0));
  }

  // Extract up to 86-bit window for any T in [3, 10] via clamped 32-bit aligned loads (zero overread, branchless
  // shift).
  METAL_FUNC uint3 load_general(uint word_idx, uint bit_off) const {
    uint r0 = words_ptr[word_idx];
    uint r1 = words_ptr[min(word_idx + 1u, last_word)];
    uint r2 = words_ptr[min(word_idx + 2u, last_word)];
    uint r3 = transition_bits >= 9u ? words_ptr[min(word_idx + 3u, last_word)] : 0u;
    uint w0 = (r0 >> bit_off) | ((r1 << 1u) << (31u - bit_off));
    uint w1 = (r1 >> bit_off) | ((r2 << 1u) << (31u - bit_off));
    uint w2 = (r2 >> bit_off) | ((r3 << 1u) << (31u - bit_off));
    return uint3(w0, w1, w2);
  }

  static METAL_FUNC uint2 decode_t10_half(uint3 raw, uint half_idx) {
    if (half_idx == 0u) {
      uint s7 = (raw.z >> 6u) & 0xFFFFu;
      uint s6 = ((raw.y >> 28u) | (raw.z << 4u)) & 0xFFFFu;
      uint s5 = ((raw.y >> 18u) | (raw.z << 14u)) & 0xFFFFu;
      uint s4 = (raw.y >> 8u) & 0xFFFFu;
      return uint2(open_trellis::state_pair_weights(s7, s6), open_trellis::state_pair_weights(s5, s4));
    }
    uint s3 = ((raw.x >> 30u) | (raw.y << 2u)) & 0xFFFFu;
    uint s2 = ((raw.x >> 20u) | (raw.y << 12u)) & 0xFFFFu;
    uint s1 = (raw.x >> 10u) & 0xFFFFu;
    uint s0 = raw.x & 0xFFFFu;
    return uint2(open_trellis::state_pair_weights(s3, s2), open_trellis::state_pair_weights(s1, s0));
  }

  METAL_FUNC uint2 decode_general_half(uint3 raw, uint half_idx) const {
    const uint T = transition_bits;
    auto st = [&](uint bit) -> uint { return open_trellis::state_field(raw.x, raw.y, raw.z, bit); };
    if (half_idx == 0u) {
      return uint2(
          open_trellis::state_pair_weights(st(7u * T), st(6u * T)),
          open_trellis::state_pair_weights(st(5u * T), st(4u * T))
      );
    }
    return uint2(
        open_trellis::state_pair_weights(st(3u * T), st(2u * T)),
        open_trellis::state_pair_weights(st(1u * T), st(0u))
    );
  }

  // Decode half (8 columns: half_idx == 0 -> cols 0..7, 1 -> cols 8..15) of a 16-column window.
  METAL_FUNC uint2 decode_window_half(uint row, uint column, uint half_idx) const {
    const uint byte = row * row_bytes + (((in_dim / 2u - column / 2u - 8u) * transition_bits) >> 3u);
    const uint word_idx = byte >> 2u;
    const uint bit_off = (byte & 3u) * 8u;
    if (transition_bits == 4u)
      return decode_t4_half(load_t4(word_idx, bit_off), half_idx);
    uint3 raw = load_general(word_idx, bit_off);
    if (transition_bits == 10u)
      return decode_t10_half(raw, half_idx);
    return decode_general_half(raw, half_idx);
  }

  // Biased weights plus TRELLIS_MXU_LEVEL_OFFSET as BF16 in store_permuted column order (even bytes, then odd bytes).
  METAL_FUNC BF16x8 levels(uint low, uint high) const {
    return as_type<BF16x8>((uint4(low, low >> 8, high, high >> 8) & 0x00FF00FFu) | 0x43004300u);
  }

  // Biased weights as exact half4 in store_permuted order (even bytes in .xy, odd bytes in .zw).
  METAL_FUNC half4 levels_half4(uint word) const {
    uint2 even_odd = uint2(word, word >> 8) & 0x00FF00FFu;
    return as_type<half4>(even_odd | 0x64006400u) - 1024.0h;
  }

  // Fused accumulate of 8 biased weights shifted by +TRELLIS_MXU_LEVEL_OFFSET (exact BF16 via `| 0x43004300u`).
  static METAL_FUNC float fma8_shifted(uint low, uint high, bfloat4 x_low, bfloat4 x_high, float acc) {
    auto four = [](uint bytes, bfloat4 x, float s) {
      bfloat2 even = as_type<bfloat2>((bytes & 0x00FF00FFu) | 0x43004300u);
      bfloat2 odd = as_type<bfloat2>(((bytes >> 8) & 0x00FF00FFu) | 0x43004300u);
      s = fma(float(even.x), float(x.x), s);
      s = fma(float(even.y), float(x.y), s);
      s = fma(float(odd.x), float(x.z), s);
      return fma(float(odd.y), float(x.w), s);
    };
    return four(high, x_high, four(low, x_low, acc));
  }

  METAL_FUNC float correction(uint input_row, float level_offset = 0.0f) const {
    return dot(bias - level_offset, float4(column_sums[input_row]));
  }

  METAL_FUNC float4 scales(uint row) const {
    return *reinterpret_cast<const device float4*>(row_scales + row) * codebook_scale;
  }

  METAL_FUNC float scale(uint row) const { return row_scales[row] * codebook_scale; }
};

METAL_FUNC TrellisSlice trellis_projection(
    const constant uzu::moe::MoeWeights& w,
    uint expert,
    uint num_shared,
    uint in_dim,
    uint out_dim,
    bool down,
    const coherent(device) device float* column_sums
) {
  expert = simd_broadcast_first(expert);
  bool shared = expert < num_shared;
  auto pick = [&](auto s_up, auto r_up, auto s_dn, auto r_dn) {
    return down ? (shared ? s_dn : r_dn) : (shared ? s_up : r_up);
  };
  auto codes = pick(w.shared_up_weights, w.routed_up_weights, w.shared_down_weights, w.routed_down_weights);
  auto scales = pick(w.shared_up_scales, w.routed_up_scales, w.shared_down_scales, w.routed_down_scales);
  auto meta =
      pick(w.shared_up_zero_points, w.routed_up_zero_points, w.shared_down_zero_points, w.routed_down_zero_points);
  uint local = shared ? expert : expert - num_shared;
  uint2 blob = reinterpret_cast<const device uint2*>(meta)[local];
  const device auto& codebook = reinterpret_cast<const device OpenTrellisCodebook*>(w.codebooks)[down];
  float4 offsets = float4(codebook.offsets[0], codebook.offsets[1], codebook.offsets[2], codebook.offsets[3]);
  uint T = blob.y;
  uint r_bytes = (16u + (in_dim / 2u - 1u) * T + 7u) >> 3u;
  uint last_word = (out_dim * r_bytes) / 4u - 1u;
  return TrellisSlice{
      reinterpret_cast<const device uint*>(codes + blob.x),
      reinterpret_cast<const device float*>(scales) + size_t(local) * out_dim,
      reinterpret_cast<const coherent(device) device float4*>(column_sums),
      codebook.scale,
      offsets / codebook.scale - float(open_trellis::WEIGHT_BIAS),
      T,
      in_dim,
      r_bytes,
      in_dim / 8u,
      last_word
  };
}

// Cooperative 4-SG Kronecker rotation (H_(dim/32) x H_32)(signs * x) for power-of-two dim in [64, 2048].
// Uses only min(dim/32, 32) * 32 floats of TGM (<= 4 KiB) with XOR swizzle (zero bank conflicts).
// For dim == 2048 (64 blocks, out-of-place), factors H_64 = H_2 x H_32 into two 32-block passes so TGM stays <= 4 KiB.
// Safe in-place (in == out) for dim <= 1024; callers pass distinct buffers when dim == 2048.
template <typename InPtr, typename OutPtr, typename SumsPtr>
METAL_FUNC void trellis_rotate_row_4sg(
    InPtr in,
    const device uint* signs,
    OutPtr out,
    SumsPtr sums,
    threadgroup float* tgm,
    uint dim,
    uint sg,
    uint lane
) {
  const uint blocks = dim / 32u;
  const float inv_sqrt_blocks = rsqrt(float(blocks));
  const uint sub = min(blocks, 32u);
  const uint halves = blocks / sub;
  float sg_sum = 0.0f;

  for (uint h = 0u; h < halves; ++h) {
    if (h > 0u)
      threadgroup_barrier(mem_flags::mem_threadgroup);
    // Pass 1: per-32-element WHT (plus H_2 across halves when dim == 2048) into XOR-swizzled TGM[sub][32].
    for (uint b = sg; b < sub; b += 4u) {
      float v = hadamard::apply_sign(float(in[b * 32u + lane]), signs, b * 32u + lane);
      if (halves == 2u) {
        float v2 = hadamard::apply_sign(float(in[(b + 32u) * 32u + lane]), signs, (b + 32u) * 32u + lane);
        v = h == 0u ? (v + v2) : (v - v2);
      }
      hadamard::simdgroup_transform<1, 32>(ushort(lane), &v);
      tgm[b * 32u + (lane ^ b)] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Pass 2: WHT-sub across the `sub` blocks along each column; sg owns columns with `col % 4 == sg`.
    for (uint col = sg; col < 32u; col += 4u) {
      uint col_perm = trellis_store_permuted(col);
      float v = lane < sub ? tgm[lane * 32u + (col ^ lane)] : 0.0f;
      for (ushort stride = 1; stride < sub; stride <<= 1) {
        float o = simd_shuffle_xor(v, stride);
        v = (lane & stride) != 0 ? (o - v) : (v + o);
      }
      bfloat bf = bfloat(v * inv_sqrt_blocks);
      if (lane < sub)
        out[(h * 32u + lane) * 32u + col_perm] = bf;
      sg_sum += simd_sum(lane < sub ? float(bf) : 0.0f);
    }
  }
  if (lane == 0)
    sums[sg] = sg_sum;
}

// SIMD dot projection for 1..4 tokens on Trellis weights (shared by M1-M2 staged and M3-M6 mega).
template <uint M, typename XPtr, typename InputRow, typename Emit>
METAL_FUNC void project_trellis_simd(
    TrellisSlice mat,
    XPtr input,
    const thread uint2 (&pairs)[M],
    uint row0,
    uint lane,
    InputRow input_row,
    Emit emit
) {
  ushort2 cell = lane_cell(lane);
  uint weight_rows[2] = {row0 + cell.x, row0 + cell.x + 8u};
  uint input_bases[M];
  UZU_UNROLL(full)
  for (uint t = 0; t < M; ++t)
    input_bases[t] = input_row(pairs[t]) * mat.row_u32_stride;

  float2 acc[M] = {};
  auto dot_half = [&](uint g, uint k, uint2 w0, uint2 w1) {
    UZU_UNROLL(full)
    for (uint t = 0; t < M; ++t) {
      BF16x8 a = as_type<BF16x8>(input[input_bases[t] + g * 8u + cell.y * 2u + k]);
      acc[t][0] = TrellisSlice::fma8_shifted(w0.x, w0.y, a.lo, a.hi, acc[t][0]);
      acc[t][1] = TrellisSlice::fma8_shifted(w1.x, w1.y, a.lo, a.hi, acc[t][1]);
    }
  };
  auto cur = mat.group_cursor(row0, lane);
  uint groups = mat.in_dim / 64u;
  if (mat.transition_bits == 4u) {
    for (uint g = 0; g < groups; ++g, cur.word0 -= 4u, cur.word1 -= 4u) {
      uint2 raw0 = mat.load_t4(cur.word0, cur.bit_off);
      uint2 raw1 = mat.load_t4(cur.word1, cur.bit_off);
      dot_half(g, 0u, TrellisSlice::decode_t4_half(raw0, 0u), TrellisSlice::decode_t4_half(raw1, 0u));
      dot_half(g, 1u, TrellisSlice::decode_t4_half(raw0, 1u), TrellisSlice::decode_t4_half(raw1, 1u));
    }
  } else if (mat.transition_bits == 10u) {
    for (uint g = 0; g < groups; ++g, cur.word0 -= 10u, cur.word1 -= 10u) {
      uint3 raw0 = mat.load_general(cur.word0, cur.bit_off);
      uint3 raw1 = mat.load_general(cur.word1, cur.bit_off);
      dot_half(g, 0u, TrellisSlice::decode_t10_half(raw0, 0u), TrellisSlice::decode_t10_half(raw1, 0u));
      dot_half(g, 1u, TrellisSlice::decode_t10_half(raw0, 1u), TrellisSlice::decode_t10_half(raw1, 1u));
    }
  } else {
    uint step = mat.transition_bits;
    for (uint g = 0; g < groups; ++g, cur.word0 -= step, cur.word1 -= step) {
      uint3 raw0 = mat.load_general(cur.word0, cur.bit_off);
      uint3 raw1 = mat.load_general(cur.word1, cur.bit_off);
      dot_half(g, 0u, mat.decode_general_half(raw0, 0u), mat.decode_general_half(raw1, 0u));
      dot_half(g, 1u, mat.decode_general_half(raw0, 1u), mat.decode_general_half(raw1, 1u));
    }
  }
  UZU_UNROLL(full)
  for (uint t = 0; t < M; ++t) {
    float2 v = acc[t];
    v += simd_shuffle_xor(v, 1u);
    v += simd_shuffle_xor(v, 8u);
    v = float2(mat.scale(weight_rows[0]), mat.scale(weight_rows[1])) *
        (v + mat.correction(input_row(pairs[t]), TRELLIS_MXU_LEVEL_OFFSET));
    if (cell.y == 0) {
      emit(t, weight_rows[0], v[0]);
      emit(t, weight_rows[1], v[1]);
    }
  }
}

// Non-MXU batched Trellis projection (M1-M4): multiplies 16 output rows by up to 16 tokens via simdgroup 8x8 MMA.
// Pairs of lanes (xor 2) each decode 1 of the 2 rows and exchange via simd_shuffle_xor, halving trellis decodes!
template <typename PairsPtr, typename XPtr, typename InputRow, typename Store>
METAL_FUNC void project_trellis_simd8(
    PairsPtr grouped_pairs,
    WorkChunk w,
    TrellisSlice mat,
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
  uint panels = tok_count > 8u ? 2u : 1u;
  uint input_bases[2];
  UZU_UNROLL(full)
  for (uint tp = 0; tp < 2; ++tp) {
    uint ti = tok0 + min(tp * 8u + cell.x, tok_count - 1u);
    input_bases[tp] = input_row(w.token_slot(grouped_pairs, ti)) * mat.row_u32_stride;
  }

  Tile<8> sums[2][2] = {};
  for (uint g = 0; g < mat.in_dim / 64u; ++g) {
    UZU_UNROLL(full)
    for (uint s = 0; s < 2; ++s) {
      uint pkt_base = g * 8u + s * 4u;
      uint4 a[2];
      UZU_UNROLL(full)
      for (uint tp = 0; tp < 2; ++tp) {
        if (tp < panels)
          a[tp] = input[input_bases[tp] + pkt_base + cell.y];
      }
      uint win_col = g * 64u + s * 32u + (cell.x / 4u) * 16u;
      uint half_win = (cell.x / 2u) & 1u;
      bool odd_x = (cell.x & 1u) != 0u;
      UZU_UNROLL(full)
      for (uint r = 0; r < 2; ++r) {
        uint rb = row0 + r * 8u;
        uint2 mine = mat.decode_window_half(rb + cell.y * 2u + (odd_x ? 1u : 0u), win_col, half_win);
        uint2 peer = simd_shuffle_xor(mine, 2u);
        uint2 p0 = odd_x ? peer : mine;
        uint2 p1 = odd_x ? mine : peer;
        half4 b0_lo = mat.levels_half4(p0.x), b0_hi = mat.levels_half4(p0.y);
        half4 b1_lo = mat.levels_half4(p1.x), b1_hi = mat.levels_half4(p1.y);
        half2 b0[4] = {b0_lo.xy, b0_lo.zw, b0_hi.xy, b0_hi.zw};
        half2 b1[4] = {b1_lo.xy, b1_lo.zw, b1_hi.xy, b1_hi.zw};
        UZU_UNROLL(full)
        for (uint tp = 0; tp < 2; ++tp) {
          if (tp >= panels)
            break;
          simdgroup_half8x8 tokens, experts;
          simdgroup_float8x8 out;
          f32_elems(out) = sums[r][tp];
          UZU_UNROLL(full)
          for (uint i = 0; i < 4; ++i) {
            f16_elems(tokens) = half2(as_type<bfloat2>(a[tp][i]));
            f16_elems(experts) = half2(b0[i][cell.x & 1u], b1[i][cell.x & 1u]);
            simdgroup_multiply_accumulate(out, tokens, experts, out);
          }
          sums[r][tp] = f32_elems(out);
        }
      }
    }
  }

  UZU_UNROLL(full)
  for (uint tp = 0; tp < 2; ++tp) {
    uint t_rel = tp * 8u + cell.x;
    if (tp < panels && t_rel < tok_count) {
      float corr = mat.correction(input_bases[tp] / mat.row_u32_stride);
      UZU_UNROLL(full)
      for (uint r = 0; r < 2; ++r) {
        uint rb = row0 + r * 8u;
        float2 sc = float2(mat.scale(rb + cell.y * 2u), mat.scale(rb + cell.y * 2u + 1u));
        store(t_rel, r * 8u + cell.y * 2u, sc * (sums[r][tp] + corr));
      }
    }
  }
}

// NAX 16x16x16 projection for Trellis experts (M5 / M6):
// Hoists T == 4 outside the K loop with cursor stepping and interleaves k=0/k=1 decode with fgemm16x16x16.
template <uint PANELS, typename PairsPtr, typename XPtr, typename InputRow, typename Store>
METAL_FUNC void project_nax(
    PairsPtr grouped_pairs,
    WorkChunk w,
    TrellisSlice mat,
    XPtr input,
    uint row0,
    uint lane,
    InputRow input_row,
    Store store
) {
  ushort2 cell = lane_cell(lane);
  auto token_row = [&](uint p, uint h) { return p * 16 + cell.x + h * 8; };
  uint input_bases[PANELS][2];
  UZU_UNROLL(full)
  for (uint h = 0; h < 2; ++h) {
    UZU_UNROLL(full)
    for (uint p = 0; p < PANELS; ++p) {
      auto pair = w.token_slot(grouped_pairs, min(token_row(p, h), w.chunk_m - 1));
      input_bases[p][h] = input_row(pair) * mat.row_u32_stride;
    }
  }

  auto mac_half = [&](uint g, uint k, uint2 w0, uint2 w1, thread Tile<16>(&sums)[PANELS]) {
    BF16x8 b0 = mat.levels(w0.x, w0.y);
    BF16x8 b1 = mat.levels(w1.x, w1.y);
    UZU_UNROLL(full)
    for (uint p = 0; p < PANELS; ++p) {
      uint pkt = g * 8u + cell.y * 2u + k;
      BF16x8 a0 = as_type<BF16x8>(input[input_bases[p][0] + pkt]);
      BF16x8 a1 = as_type<BF16x8>(input[input_bases[p][1] + pkt]);
      sums[p] = fgemm16x16x16(BF16x8(a0.lo, a1.lo), BF16x8(b0.lo, b1.lo), sums[p]);
      sums[p] = fgemm16x16x16(BF16x8(a0.hi, a1.hi), BF16x8(b0.hi, b1.hi), sums[p]);
    }
  };

  Tile<16> sums[PANELS] = {};
  auto cur = mat.group_cursor(row0, lane);
  uint groups = mat.in_dim / 64u;
  if (mat.transition_bits == 4u) {
    for (uint g = 0; g < groups; ++g, cur.word0 -= 4u, cur.word1 -= 4u) {
      uint2 raw0 = mat.load_t4(cur.word0, cur.bit_off);
      uint2 raw1 = mat.load_t4(cur.word1, cur.bit_off);
      mac_half(g, 0u, TrellisSlice::decode_t4_half(raw0, 0u), TrellisSlice::decode_t4_half(raw1, 0u), sums);
      mac_half(g, 1u, TrellisSlice::decode_t4_half(raw0, 1u), TrellisSlice::decode_t4_half(raw1, 1u), sums);
    }
  } else if (mat.transition_bits == 10u) {
    for (uint g = 0; g < groups; ++g, cur.word0 -= 10u, cur.word1 -= 10u) {
      uint3 raw0 = mat.load_general(cur.word0, cur.bit_off);
      uint3 raw1 = mat.load_general(cur.word1, cur.bit_off);
      mac_half(g, 0u, TrellisSlice::decode_t10_half(raw0, 0u), TrellisSlice::decode_t10_half(raw1, 0u), sums);
      mac_half(g, 1u, TrellisSlice::decode_t10_half(raw0, 1u), TrellisSlice::decode_t10_half(raw1, 1u), sums);
    }
  } else {
    uint step = mat.transition_bits;
    for (uint g = 0; g < groups; ++g, cur.word0 -= step, cur.word1 -= step) {
      uint3 raw0 = mat.load_general(cur.word0, cur.bit_off);
      uint3 raw1 = mat.load_general(cur.word1, cur.bit_off);
      mac_half(g, 0u, mat.decode_general_half(raw0, 0u), mat.decode_general_half(raw1, 0u), sums);
      mac_half(g, 1u, mat.decode_general_half(raw0, 1u), mat.decode_general_half(raw1, 1u), sums);
    }
  }

  float4 scale = mat.scales(row0 + cell.y * 4u);
  UZU_UNROLL(full)
  for (uint p = 0; p < PANELS; ++p) {
    UZU_UNROLL(full)
    for (uint h = 0; h < 2; ++h) {
      uint i = token_row(p, h);
      float4 v = scale * ((h ? sums[p].hi : sums[p].lo) +
                          mat.correction(input_bases[p][h] / mat.row_u32_stride, TRELLIS_MXU_LEVEL_OFFSET));
      if (i < w.chunk_m)
        store(i, cell.y * 4u, v);
    }
  }
}
