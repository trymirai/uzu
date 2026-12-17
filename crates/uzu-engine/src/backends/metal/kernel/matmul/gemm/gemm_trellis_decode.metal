#include "../../common/dsl.h"
#include "../../common/unpack.h"
#include "../common/quant_unpack.h"
#include "common/trellis.h"

using namespace metal;
using namespace uzu::gemm;
using uzu::trellis_open::OpenTrellisCodebook;
using uzu::trellis_tail_biting::TailBitingParams;

template <bool TAIL_BITING>
VARIANTS(TAIL_BITING, false, true)
KERNEL(GemmTrellisDecode)(
    const device uint8_t* activations,
    const device float4* column_group_sums OPTIONAL(!TAIL_BITING),
    const device float* activation_scales OPTIONAL(!TAIL_BITING),
    const device uint8_t* codes,
    const device uint8_t* row_scales,
    const constant OpenTrellisCodebook& codebook OPTIONAL(!TAIL_BITING),
    const constant TailBitingParams& tail_params OPTIONAL(TAIL_BITING),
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
    const uint coarse_bits SPECIALIZE,
    const uint fine_bits SPECIALIZE,
    const uint panel GROUPS(m.div_ceil(panel_size)),
    const uint row_block GROUPS(n.div_ceil(16)),
    const uint lane THREADS(METAL_SIMD_SIZE),
    const uint simdgroup THREADS(4)
) {
  using Decoder = trellis::Decoder<TAIL_BITING>;
  using Epilogue = trellis::Epilogue<TAIL_BITING>;
  constexpr uint LANES = TAIL_BITING ? 8 : METAL_SIMD_SIZE;
  constexpr uint ROWS = TAIL_BITING ? 1 : 4;
  constexpr uint TOKENS = TAIL_BITING ? 4 : TRELLIS_DECODE_MAX_BATCH;
  const Decoder decoder{
      codes,
      row_scales,
      &tail_params,
      {vector_width, transition_bits, restart_columns},
      coarse_bits,
      fine_bits,
      k
  };
  const Epilogue epilogue{&codebook, column_group_sums, activation_scales, row_scales};
  const uint first_row = row_block * 16 + simdgroup * 4 + lane / LANES;
  const uint first_token = panel * panel_size;
  const uint count = full_tile || !TAIL_BITING ? panel_size : min(panel_size, m - first_token);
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
  float sums[TOKENS][ROWS] = {};
#pragma clang loop unroll_count(TAIL_BITING ? 2 : 1)
  for (uint column = (lane % LANES) * Decoder::COLUMNS; column < k; column += LANES * Decoder::COLUMNS) {
    typename Decoder::Window windows[ROWS];
    METAL_PRAGMA_UNROLL
    for (uint r = 0; r < ROWS; ++r) {
      windows[r] = decoder.template load<false>(rows[r], column);
    }
    METAL_PRAGMA_UNROLL
    for (uint q = 0; q < Decoder::COLUMNS / 4; ++q) {
      METAL_PRAGMA_UNROLL
      for (uint i = 0; i < TOKENS; ++i) {
        if (i >= count)
          continue;
        const uint offset = (first_token + i) * k + column + 4 * q;
        float4 x;
        if constexpr (TAIL_BITING) {
          x = float4(reinterpret_cast<const device packed_vec<bfloat, 4>*>(activations)[offset / 4]);
        } else {
          x = float4(unpack_word_i8_to_f16(*reinterpret_cast<const device uint*>(activations + offset)));
        }
        METAL_PRAGMA_UNROLL
        for (uint r = 0; r < ROWS; ++r) {
          const float4 w = Decoder::template quad<true>(windows[r], q);
          sums[i][r] += dot(w, x);
        }
      }
    }
  }
  METAL_PRAGMA_UNROLL
  for (uint i = 0; i < TOKENS; ++i) {
    if (i >= count)
      continue;
    METAL_PRAGMA_UNROLL
    for (uint r = 0; r < ROWS; ++r) {
      typename Epilogue::Sum sum;
      if constexpr (TAIL_BITING) {
        sum = sums[i][r];
        for (uint step = LANES / 2; step > 0; step /= 2)
          sum += simd_shuffle_xor(sum, step);
      } else {
        // Lane partials are exact integers in float, so the cross-lane sum is an int simd_sum.
        sum = simd_sum(int(sums[i][r]));
      }
      const uint token = first_token + i;
      if (lane % LANES == 0 && live[r]) {
        float value = epilogue.template finish<false>(sum, token, rows[r]);
        if constexpr (TAIL_BITING) {
          value *= tail_params.code_scale * float(reinterpret_cast<const device half*>(row_scales)[rows[r]]);
        }
        output[token * output_stride + first_row + r] = bfloat(value);
      }
    }
  }
}
