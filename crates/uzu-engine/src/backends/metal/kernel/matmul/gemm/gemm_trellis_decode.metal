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
  using Decoder = trellis::Decoder;
  using Epilogue = trellis::Epilogue<false>;
  constexpr uint ROWS = 4;
  const Decoder decoder{codes, {vector_width, transition_bits, restart_columns}, k};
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
    uint4 windows[ROWS];
    METAL_PRAGMA_UNROLL
    for (uint r = 0; r < ROWS; ++r) {
      windows[r] = decoder.load(rows[r], column);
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
          const float4 w = Decoder::quad<true>(windows[r], q);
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
        output[token * output_stride + first_row + r] = bfloat(epilogue.template finish<false>(sum, token, rows[r]));
    }
  }
}

#define INPUT_SUM_SIMDGROUPS 4

KERNEL(GemmTailBitingInputSums)(
    const device uint4* activations,
    device float* sums,
    const constant uint& m,
    const constant uint& k,
    const uint token GROUPS(m),
    const uint lane THREADS(METAL_SIMD_SIZE),
    const uint simdgroup THREADS(INPUT_SUM_SIMDGROUPS)
) {
  float4 sum = 0.0f;
  for (uint i = simdgroup * METAL_SIMD_SIZE + lane; i < k / 8; i += INPUT_SUM_SIMDGROUPS * METAL_SIMD_SIZE) {
    const uint4 values = activations[token * (k / 8) + i];
    sum += float4(as_type<vec<bfloat, 4>>(values.xy)) + float4(as_type<vec<bfloat, 4>>(values.zw));
  }
  const float total = simd_sum(sum.x + sum.y + sum.z + sum.w);
  if (lane == 0)
    sums[token * INPUT_SUM_SIMDGROUPS + simdgroup] = total;
}

#define TAIL_BITING_SIMDGROUPS (16 / (1 + TOKENS / 32 + TOKENS / 64))

template <uint TOKENS>
VARIANTS(TOKENS, 1, 8, 32, 64)
KERNEL(GemmTailBitingDecode)(
    const device uint8_t* activations,
    const device uint8_t* codes,
    const device uint8_t* row_scales,
    const constant TailBitingParams& params,
    const device float* input_sums OPTIONAL(fractional_center),
    device bfloat* output,
    const constant uint& m,
    const constant uint& k,
    const constant uint& n,
    const constant uint& output_stride,
    const bool full_tile SPECIALIZE,
    const uint coarse_bits SPECIALIZE,
    const uint fine_bits SPECIALIZE,
    const bool fractional_center SPECIALIZE,
    threadgroup float partials[TAIL_BITING_SIMDGROUPS * TOKENS * 16],
    const uint group_x GROUPS(m.div_ceil(TOKENS)),
    const uint group_y GROUPS(n.div_ceil(16)),
    const uint lane THREADS(METAL_SIMD_SIZE),
    const uint simdgroup THREADS(TAIL_BITING_SIMDGROUPS)
) {
  constexpr uint BAND = 2;
  const uint panels = (m + TOKENS - 1) / TOKENS;
  const uint row_blocks = (n + 15) / 16;
  const uint group = group_y * panels + group_x;
  const uint band = group / (row_blocks * BAND) * BAND;
  const uint band_group = group - band * row_blocks;
  const uint band_panels = min(BAND, panels - band);
  const uint panel = band + band_group % band_panels;
  const uint row_block = band_group / band_panels;
  constexpr uint SIMDGROUPS = TAIL_BITING_SIMDGROUPS;
  const PairLane cell = PairLane::from(lane);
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
    for (uint tile = simdgroup * 4 + cell.tile; tile < tiles; tile += 4 * SIMDGROUPS) {
      const Pair window = Pair::load(row_codes + tile * tile_words, cell, coarse_bits, fine_bits);
      METAL_PRAGMA_UNROLL
      for (uint phase = 0; phase < 4; ++phase) {
        const uint2 levels = window.decode_phase(cell.pair, phase, coarse_bits, fine_bits);
        const float4 x = float4(input[(first_token * k + tile * 16) / 4 + phase]);
        sums += float2(dot(x, float4(biased_bytes(levels.x))), dot(x, float4(biased_bytes(levels.y))));
        input_sum += dot(x, float4(1.0f));
      }
    }
    float2 sum = sums - center * input_sum;
    sum += simd_shuffle_xor(sum, 1);
    sum += simd_shuffle_xor(sum, 8);
    if (cell.tile == 0)
      *reinterpret_cast<threadgroup float2*>(partials + simdgroup * 16 + 2 * cell.pair) = sum;
  } else {
    constexpr uint BATCHES = TOKENS / 8;
    simdgroup_matrix<float, 8, 8> sums[BATCHES][2];
    METAL_PRAGMA_UNROLL
    for (uint b = 0; b < BATCHES; ++b)
      sums[b][0] = sums[b][1] = simdgroup_matrix<float, 8, 8>(0.0f);
    const uint input_tile = cell.pair / 2;
    const uint input_half = cell.pair % 2;
    for (uint base = simdgroup * 4; base < tiles; base += 4 * SIMDGROUPS) {
      half4 weights[2][4] = {};
      if (full_tile || base + cell.tile < tiles) {
        const Pair window = Pair::load(row_codes + (base + cell.tile) * tile_words, cell, coarse_bits, fine_bits);
        METAL_PRAGMA_UNROLL
        for (uint phase = 0; phase < 4; ++phase) {
          const uint2 levels = window.decode_phase(cell.pair, phase, coarse_bits, fine_bits);
          METAL_PRAGMA_UNROLL
          for (uint r = 0; r < 2; ++r)
            weights[r][phase] = biased_bytes(levels[r]) - half(floor(center));
        }
      }
      METAL_PRAGMA_UNROLL
      for (uint b = 0; b < BATCHES; ++b) {
        if (8 * b >= count)
          continue;
        vec<bfloat, 4> x[2][2] = {};
        METAL_PRAGMA_UNROLL
        for (uint t = 0; t < 2; ++t) {
          const uint token = 8 * b + 2 * cell.tile + t;
          if (full_tile || (token < count && base + input_tile < tiles)) {
            const uint index = (first_token + token) * k / 8 + (base + input_tile) * 2 + input_half;
            const uint4 values = reinterpret_cast<const device uint4*>(activations)[index];
            x[t][0] = as_type<vec<bfloat, 4>>(values.xy);
            x[t][1] = as_type<vec<bfloat, 4>>(values.zw);
          }
        }
        METAL_PRAGMA_UNROLL
        for (uint q = 0; q < 8; ++q) {
          simdgroup_matrix<bfloat, 8, 8> right;
          reinterpret_cast<thread vec<bfloat, 2>&>(right.thread_elements()) =
              vec<bfloat, 2>(x[0][q / 4][q % 4], x[1][q / 4][q % 4]);
          METAL_PRAGMA_UNROLL
          for (uint r = 0; r < 2; ++r) {
            simdgroup_matrix<half, 8, 8> left;
            reinterpret_cast<thread half2&>(left.thread_elements()) =
                half2(weights[r][q / 4][q % 4], weights[r][2 + q / 4][q % 4]);
            simdgroup_multiply_accumulate(sums[b][r], left, right, sums[b][r]);
          }
        }
      }
    }
    METAL_PRAGMA_UNROLL
    for (uint b = 0; b < BATCHES; ++b) {
      METAL_PRAGMA_UNROLL
      for (uint r = 0; r < 2; ++r) {
        const float2 values = reinterpret_cast<thread float2&>(sums[b][r].thread_elements());
        METAL_PRAGMA_UNROLL
        for (uint t = 0; t < 2; ++t)
          partials[(simdgroup * TOKENS + 8 * b + 2 * cell.tile + t) * 16 + 2 * cell.pair + r] = values[t];
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  constexpr uint OUTPUTS = TOKENS * 16;
  for (uint index = simdgroup * METAL_SIMD_SIZE + lane; index < OUTPUTS; index += SIMDGROUPS * METAL_SIMD_SIZE) {
    const uint token = index / 16;
    const uint row = row_block * 16 + index % 16;
    if (!full_tile && (token >= count || row >= n))
      continue;
    float sum = 0.0f;
    METAL_PRAGMA_UNROLL
    for (uint slice = 0; slice < SIMDGROUPS; ++slice)
      sum += partials[slice * OUTPUTS + index];
    if (fractional_center) {
      const float4 input_sum = reinterpret_cast<const device float4*>(input_sums)[first_token + token];
      sum -= fract(center) * dot(input_sum, float4(1.0f));
    }
    output[(first_token + token) * output_stride + row] =
        bfloat(sum * params.code_scale * float(reinterpret_cast<const device half*>(row_scales)[row]));
  }
}
