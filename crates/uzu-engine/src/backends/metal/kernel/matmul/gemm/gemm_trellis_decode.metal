#include "../../common/dsl.h"
#include "../../common/matmul.h"
#include "../../common/unpack.h"
#include "../../generated/activation_transform.h"
#include "common/trellis.h"

using namespace metal;
using namespace uzu::gemm;
using uzu::activation_transform::PAIRED_ROWS_SUM_COLUMNS;
using uzu::matmul::elements;
using uzu::trellis_open::OpenTrellisCodebook;
using uzu::trellis_tail_biting::Pair;
using uzu::trellis_tail_biting::TailBitingParams;

KERNEL(GemmTrellisDecode)(
    const device uint8_t* activations,
    const device float4* column_group_sums,
    const device float* activation_scales,
    const device uint8_t* codes,
    const device uint8_t* row_scales,
    const constant OpenTrellisCodebook& codebook,
    const device uint* gather_indices OPTIONAL(gathered),
    const constant uint& gather_first_row OPTIONAL(gathered),
    const constant uint& gather_row_count OPTIONAL(gathered),
    device bfloat* output,
    const constant uint& m,
    const constant uint& k,
    const constant uint& n,
    const constant uint& output_stride,
    const uint panel_size SPECIALIZE,
    const bool full_tile SPECIALIZE,
    const bool gathered SPECIALIZE,
    const uint vector_width SPECIALIZE,
    const uint transition_bits SPECIALIZE,
    const uint restart_columns SPECIALIZE,
    const uint panel GROUPS(m.div_ceil(panel_size)),
    const uint row_block GROUPS(n.div_ceil(if panel_size > 4 {32} else {16})),
    const uint lane THREADS(METAL_SIMD_SIZE),
    const uint simdgroup THREADS(4)
) {
  using Decoder = trellis::Decoder;
  using Epilogue = trellis::Epilogue<false>;
  const Decoder decoder{codes, {vector_width, transition_bits, restart_columns}, k};
  const Epilogue epilogue{&codebook, column_group_sums, activation_scales, row_scales};
  const uint first_token = panel * panel_size;
  if (panel_size > 4) {
    // A SIMD group multiplies eight decoded rows by up to eight tokens. Each
    // lane decodes 16 columns and supplies two tokens of the transposed input.
    const ushort2 cell = uzu::matmul::lane_cell(lane);
    const uint first_row = row_block * 32 + simdgroup * 8;
    if (first_row >= n)
      return;
    const uint row = first_row + cell.x;
    const uint token = first_token + 2 * cell.y;
    const auto input = reinterpret_cast<const device uint4*>(activations);
    const uint x0 = min(token, m - 1) * (k / 16) + cell.x / 2;
    const uint x1 = min(token + 1, m - 1) * (k / 16) + cell.x / 2;
    const uint shift = (cell.x % 2) * 8;
    // Even 2048 * 128 * 57 fits in the exact integer range of FP32.
    int2 sums = 0;
    for (uint start = 0; start < k; start += 2048) {
      simdgroup_float8x8 acc(0.0f);
      for (uint base = start; base < min(start + 2048, k); base += trellis::K_STEP) {
        const uint4 window = decoder.load(full_tile ? row : min(row, n - 1), base + cell.y * 16);
        const uint4 a = input[x0 + base / 16];
        const uint4 b = input[x1 + base / 16];
        METAL_PRAGMA_UNROLL
        for (uint q = 0; q < 4; ++q) {
          const half4 w = Decoder::quad<true>(window, q);
          const half2 xa = unpack_word_i8_to_f16(a[q] >> shift).xz;
          const half2 xb = unpack_word_i8_to_f16(b[q] >> shift).xz;
          METAL_PRAGMA_UNROLL
          for (uint i = 0; i < 2; ++i) {
            simdgroup_half8x8 left, right;
            elements(left) = half2(w[2 * i], w[2 * i + 1]);
            elements(right) = half2(xa[i], xb[i]);
            simdgroup_multiply_accumulate(acc, left, right, acc);
          }
        }
      }
      sums += int2(elements(acc));
    }
    METAL_PRAGMA_UNROLL
    for (uint i = 0; i < 2; ++i) {
      if (row < n && token + i < m)
        output[(token + i) * output_stride + row] = bfloat(epilogue.template finish<false>(sums[i], token + i, row));
    }
    return;
  }

  // Small panels and per-token gathers use scalar dot products.
  constexpr uint ROWS = 4;
  const uint first_row = row_block * 16 + simdgroup * ROWS;
  if (!full_tile && first_row >= n)
    return;
  uint rows[ROWS];
  bool live[ROWS];
  METAL_PRAGMA_UNROLL
  for (uint r = 0; r < ROWS; ++r) {
    const uint output_row = first_row + r;
    live[r] = full_tile || output_row < n;
    // A gathered output reads weight row gather_indices[token * n + output_row] - gather_first_row and is left
    // untouched when that row is outside the gathered window.
    const uint row = gathered && live[r] ? gather_indices[first_token * n + output_row] - gather_first_row : output_row;
    live[r] = live[r] && (!gathered || row < gather_row_count);
    rows[r] = live[r] ? row : 0;
  }
  float sums[4][ROWS] = {};
#pragma clang loop unroll_count(1)
  for (uint column = lane * Decoder::COLUMNS; column < k; column += METAL_SIMD_SIZE * Decoder::COLUMNS) {
    uint4 windows[ROWS];
    METAL_PRAGMA_UNROLL
    for (uint r = 0; r < ROWS; ++r) {
      windows[r] = decoder.load(rows[r], column);
    }
    METAL_PRAGMA_UNROLL
    for (uint q = 0; q < Decoder::COLUMNS / 4; ++q) {
      METAL_PRAGMA_UNROLL
      for (uint i = 0; i < panel_size; ++i) {
        const uint offset = (first_token + i) * k + column + 4 * q;
        const float4 x = float4(unpack_word_i8_to_f16(*reinterpret_cast<const device uint*>(activations + offset)));
        METAL_PRAGMA_UNROLL
        for (uint r = 0; r < ROWS; ++r) {
          const float4 w = float4(Decoder::quad<true>(windows[r], q));
          sums[i][r] += dot(w, x);
        }
      }
    }
  }
  METAL_PRAGMA_UNROLL
  for (uint i = 0; i < panel_size; ++i) {
    METAL_PRAGMA_UNROLL
    for (uint r = 0; r < ROWS; ++r) {
      // Lane partials are exact integers in float, so the cross-lane sum is an int simd_sum.
      const int sum = simd_sum(int(sums[i][r]));
      const uint token = first_token + i;
      if (lane == 0 && live[r])
        output[token * output_stride + first_row + r] = bfloat(epilogue.template finish<false>(sum, token, rows[r]));
    }
  }
}

#define TAIL_BITING_SIMDGROUPS (16 >> (TOKENS / 32))

template <uint TOKENS>
VARIANTS(TOKENS, 1, 8, 32, 64)
KERNEL(GemmTailBitingDecode)(
    const device uint8_t* activations,
    const device uint8_t* codes,
    const device uint8_t* row_scales,
    const constant TailBitingParams& params,
    device bfloat* output,
    const constant uint& m,
    const constant uint& k,
    const constant uint& n,
    const constant uint& output_stride,
    const bool full_tile SPECIALIZE,
    const uint coarse_bits SPECIALIZE,
    const uint fine_bits SPECIALIZE,
    threadgroup float partials[TAIL_BITING_SIMDGROUPS * TOKENS * 16],
    const uint group_x GROUPS(m.div_ceil(TOKENS)),
    const uint group_y GROUPS(n.div_ceil(16)),
    const uint lane THREADS(METAL_SIMD_SIZE),
    const uint simdgroup THREADS(TAIL_BITING_SIMDGROUPS)
) {
  uint panel = group_x;
  uint row_block = group_y;
  // Only prefill can have multiple panels. Keep adjacent pairs of panels
  // together for weight reuse without doing the divisions in decode.
  if constexpr (TOKENS == 64) {
    const uint panels = (m + TOKENS - 1) / TOKENS;
    const uint blocks = (n + 15) / 16;
    const uint group = group_y * panels + group_x;
    const uint band = group / (blocks * 2) * 2;
    const uint index = group - band * blocks;
    const uint width = min(2u, panels - band);
    panel = band + index % width;
    row_block = index / width;
  }
  constexpr uint SIMDGROUPS = TAIL_BITING_SIMDGROUPS;
  const ushort2 cell = uzu::matmul::lane_cell(lane);
  const uint tiles = k / 16;
  const uint tile_words = 2 * coarse_bits + 8 * fine_bits;
  const device uint* row_codes = reinterpret_cast<const device uint*>(codes) + row_block * tiles * tile_words;
  const auto input = reinterpret_cast<const device packed_vec<bfloat, 4>*>(activations);
  const uint first_token = panel * TOKENS;
  const uint count = full_tile ? TOKENS : min(TOKENS, m - first_token);
  const float center = 1024.0f + params.center;
  if constexpr (TOKENS == 1) {
    float2 sums = 0.0f;
    float input_sum = 0.0f;
    for (uint tile = simdgroup * 4 + cell.y; tile < tiles; tile += 4 * SIMDGROUPS) {
      const Pair window = Pair::load(row_codes + tile * tile_words, cell.x, coarse_bits, fine_bits);
      METAL_PRAGMA_UNROLL
      for (uint phase = 0; phase < 4; ++phase) {
        const uint2 levels = window.decode_phase(cell.x, phase, coarse_bits, fine_bits);
        const float4 x = float4(input[(first_token * k + tile * 16) / 4 + phase]);
        sums += float2(dot(x, float4(biased_bytes(levels.x))), dot(x, float4(biased_bytes(levels.y))));
        input_sum += dot(x, float4(1.0f));
      }
    }
    float2 sum = sums - center * input_sum;
    sum += simd_shuffle_xor(sum, 1);
    sum += simd_shuffle_xor(sum, 8);
    if (cell.y == 0)
      *reinterpret_cast<threadgroup float2*>(partials + simdgroup * 16 + 2 * cell.x) = sum;
  } else {
    constexpr uint BATCHES = TOKENS / 8;
    const auto pairs = reinterpret_cast<const device uint4*>(activations);
    uzu::trellis_tail_biting::PairAccumulator acc[BATCHES];
    const uint input_tile = cell.x / 2;
    const uint input_half = cell.x % 2;
    for (uint base = simdgroup * 4; base < tiles; base += 4 * SIMDGROUPS) {
      half2 weights[2][8] = {};
      if (full_tile || base + cell.y < tiles) {
        const Pair window = Pair::load(row_codes + (base + cell.y) * tile_words, cell.x, coarse_bits, fine_bits);
        METAL_PRAGMA_UNROLL
        for (uint phase = 0; phase < 4; ++phase) {
          const uint2 levels = window.decode_phase(cell.x, phase, coarse_bits, fine_bits);
          METAL_PRAGMA_UNROLL
          for (uint r = 0; r < 2; ++r) {
            // PairRows orders K to match the two packed half2s from each word.
            const half4 w = biased_bytes(levels[r]);
            weights[r][2 * phase] = w.xz;
            weights[r][2 * phase + 1] = w.yw;
          }
        }
      }
      METAL_PRAGMA_UNROLL
      for (uint b = 0; b < BATCHES; ++b) {
        if (8 * b >= count)
          continue;
        uint4 inputs[2] = {};
        const uint token = 8 * b + 2 * cell.y;
        if (full_tile || (token < count && base + input_tile < tiles)) {
          const uint index = (first_token + token) / 2 * (k / 4) + (base + input_tile) * 4 + input_half * 2;
          inputs[0] = pairs[index];
          inputs[1] = pairs[index + 1];
        }
        METAL_PRAGMA_UNROLL
        for (uint q = 0; q < 8; ++q) {
          acc[b].accumulate(as_type<bfloat2>(inputs[q / 4][q % 4]), weights[0][q], weights[1][q]);
        }
      }
    }
    METAL_PRAGMA_UNROLL
    for (uint b = 0; b < BATCHES; ++b) {
      METAL_PRAGMA_UNROLL
      for (uint r = 0; r < 2; ++r) {
        const float2 values = acc[b].sums[r];
        METAL_PRAGMA_UNROLL
        for (uint t = 0; t < 2; ++t)
          partials[(simdgroup * TOKENS + 8 * b + 2 * cell.y + t) * 16 + 2 * cell.x + r] = values[t];
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  constexpr uint OUTPUTS = TOKENS * 16;
  for (uint index = simdgroup * METAL_SIMD_SIZE + lane; index < OUTPUTS; index += SIMDGROUPS * METAL_SIMD_SIZE) {
    const uint token = index / 16;
    const uint row = row_block * 16 + index % 16;
    if (!full_tile && token >= count)
      continue;
    float sum = 0.0f;
    METAL_PRAGMA_UNROLL
    for (uint slice = 0; slice < SIMDGROUPS; ++slice)
      sum += partials[slice * OUTPUTS + index];
    if constexpr (TOKENS > 1) {
      const uint sum_tiles = (k + PAIRED_ROWS_SUM_COLUMNS - 1) / PAIRED_ROWS_SUM_COLUMNS;
      const auto row_sums = reinterpret_cast<const device float*>(activations + (m + m % 2) * k * sizeof(bfloat)) +
                            (first_token + token) * sum_tiles;
      float input_sum = 0.0f;
      // The 16 lanes writing one token share its activation sum. Even the
      // lanes beyond the last output row participate in this reduction.
      for (uint tile = index % 16; tile < sum_tiles; tile += 16)
        input_sum += row_sums[tile];
      METAL_PRAGMA_UNROLL
      for (ushort stride = 1; stride < 16; stride *= 2)
        input_sum += simd_shuffle_xor(input_sum, stride);
      sum -= center * input_sum;
    }
    if (!full_tile && row >= n)
      continue;
    output[(first_token + token) * output_stride + row] =
        bfloat(sum * params.code_scale * float(reinterpret_cast<const device half*>(row_scales)[row]));
  }
}
