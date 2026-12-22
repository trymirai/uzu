#include "../../common/dsl.h"
#include "../../common/unpack.h"
#include "../common/quant_unpack.h"
#include "common/trellis.h"

using namespace metal;
using namespace uzu::gemm;
using uzu::trellis_open::OpenTrellisCodebook;
using uzu::trellis_tail_biting::Pair;
using uzu::trellis_tail_biting::PairLane;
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
    const uint row_block GROUPS(n.div_ceil(16)),
    const uint lane THREADS(METAL_SIMD_SIZE),
    const uint simdgroup THREADS(4)
) {
  using Decoder = trellis::Decoder<false>;
  using Epilogue = trellis::Epilogue<false>;
  constexpr uint ROWS = 4;
  const Decoder decoder{codes, row_scales, nullptr, {vector_width, transition_bits, restart_columns}, 0, 0, k};
  const Epilogue epilogue{&codebook, column_group_sums, activation_scales, row_scales};
  const uint first_row = row_block * 16 + simdgroup * 4;
  const uint first_token = panel * panel_size;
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
  float sums[TRELLIS_DECODE_MAX_BATCH][ROWS] = {};
#pragma clang loop unroll_count(1)
  for (uint column = lane * Decoder::COLUMNS; column < k; column += METAL_SIMD_SIZE * Decoder::COLUMNS) {
    typename Decoder::Window windows[ROWS];
    METAL_PRAGMA_UNROLL
    for (uint r = 0; r < ROWS; ++r) {
      windows[r] = decoder.template load<false>(rows[r], column);
    }
    METAL_PRAGMA_UNROLL
    for (uint q = 0; q < Decoder::COLUMNS / 4; ++q) {
      METAL_PRAGMA_UNROLL
      for (uint i = 0; i < TRELLIS_DECODE_MAX_BATCH; ++i) {
        if (i >= panel_size)
          continue;
        const uint offset = (first_token + i) * k + column + 4 * q;
        const float4 x = float4(unpack_word_i8_to_f16(*reinterpret_cast<const device uint*>(activations + offset)));
        METAL_PRAGMA_UNROLL
        for (uint r = 0; r < ROWS; ++r) {
          const float4 w = Decoder::template quad<true>(windows[r], q);
          sums[i][r] += dot(w, x);
        }
      }
    }
  }
  METAL_PRAGMA_UNROLL
  for (uint i = 0; i < TRELLIS_DECODE_MAX_BATCH; ++i) {
    if (i >= panel_size)
      continue;
    METAL_PRAGMA_UNROLL
    for (uint r = 0; r < ROWS; ++r) {
      // Lane partials are exact integers in float, so the cross-lane sum is an int simd_sum.
      const int sum = simd_sum(int(sums[i][r]));
      const uint token = first_token + i;
      if (lane == 0 && live[r])
        output[token * output_stride + first_row + r] =
            bfloat(epilogue.template finish<false>(sum, token, rows[r]));
    }
  }
}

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
    const uint panel_size SPECIALIZE,
    const bool full_tile SPECIALIZE,
    const uint coarse_bits SPECIALIZE,
    const uint fine_bits SPECIALIZE,
    threadgroup float partials[16 * 4 * 16],
    const uint panel GROUPS(m.div_ceil(panel_size)),
    const uint row_block GROUPS(n.div_ceil(16)),
    const uint lane THREADS(METAL_SIMD_SIZE),
    const uint simdgroup THREADS(16)
) {
  constexpr uint TOKENS = 4;
  const PairLane cell = PairLane::from(lane);
  const uint tiles = k / 16;
  const uint tile_words = 2 * coarse_bits + 8 * fine_bits;
  const device uint* row_codes = reinterpret_cast<const device uint*>(codes) + row_block * tiles * tile_words;
  const auto input = reinterpret_cast<const device packed_vec<bfloat, 4>*>(activations);
  const uint first_token = panel * panel_size;
  const uint count = full_tile ? panel_size : min(panel_size, m - first_token);
  float2 sums[TOKENS] = {};
  float input_sums[TOKENS] = {};
  for (uint tile = simdgroup * 4 + cell.tile; tile < tiles; tile += 64) {
    const Pair window = Pair::load(row_codes + tile * tile_words, cell, coarse_bits, fine_bits);
    METAL_PRAGMA_UNROLL
    for (uint phase = 0; phase < 4; ++phase) {
      const uint2 levels = window.decode_phase(cell.pair, phase, coarse_bits, fine_bits);
      const float4 even = float4(biased_bytes(levels.x)), odd = float4(biased_bytes(levels.y));
      METAL_PRAGMA_UNROLL
      for (uint i = 0; i < TOKENS; ++i) {
        if (i >= count)
          continue;
        const float4 x = float4(input[((first_token + i) * k + tile * 16) / 4 + phase]);
        sums[i] += float2(dot(x, even), dot(x, odd));
        input_sums[i] += dot(x, float4(1.0f));
      }
    }
  }
  METAL_PRAGMA_UNROLL
  for (uint i = 0; i < TOKENS; ++i) {
    if (i >= count)
      continue;
    float2 sum = sums[i] - (1024.0f + params.center) * input_sums[i];
    sum += simd_shuffle_xor(sum, 1);
    sum += simd_shuffle_xor(sum, 8);
    if (cell.tile == 0)
      *reinterpret_cast<threadgroup float2*>(partials + (simdgroup * TOKENS + i) * 16 + 2 * cell.pair) = sum;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint row = row_block * 16 + lane;
  if (simdgroup != 0 || lane >= 16 || (!full_tile && row >= n))
    return;
  const float scale = params.code_scale * float(reinterpret_cast<const device half*>(row_scales)[row]);
  METAL_PRAGMA_UNROLL
  for (uint i = 0; i < TOKENS; ++i) {
    if (i >= count)
      continue;
    float sum = 0.0f;
    METAL_PRAGMA_UNROLL
    for (uint slice = 0; slice < 16; ++slice)
      sum += partials[(slice * TOKENS + i) * 16 + lane];
    output[(first_token + i) * output_stride + row] = bfloat(sum * scale);
  }
}
