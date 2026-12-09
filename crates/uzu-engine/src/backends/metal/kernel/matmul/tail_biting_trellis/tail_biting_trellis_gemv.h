#pragma once

#include "../../common/integral_constant.h"
#include "../gemv/common/reduce.h"
#include "../gemv/common/tile.h"
#include "tail_biting_trellis_decode.h"

namespace uzu {
namespace tail_biting_trellis {

// One lane's 16-column tile-row slice (steps `4*rr .. 4*rr+3` for `rr = row % 16`).
// `run` holds the MSB-aligned circular coarse bit window for those four steps; `fine` holds split-code fine words.
template <typename Tile, uint CODE>
struct TileSlice {
  using C = Code<CODE>;

  UZU_CONST uint STATES_PER_LANE = 4;
  UZU_CONST uint VALUES_PER_LANE = STATES_PER_LANE * V;
  UZU_CONST uint BLOCK_LANES = Tile::REDUCTION_LANES * Tile::K_SPLIT;
  UZU_CONST uint BLOCK_VALUES = BLOCK_LANES * VALUES_PER_LANE;

private:
  UZU_CONST uint SPAN_BITS = (STATES_PER_LANE - 1u) * C::COARSE_BITS + C::L;
  UZU_CONST uint RUN_WORDS = (SPAN_BITS + 31u) / 32u;
  UZU_CONST uint RAW_WORDS = RUN_WORDS + 1u;
  UZU_CONST uint FINE_WORDS = C::FINE_BITS == 0 ? 0 : C::FINE_BITS == 2 ? 1 : C::FINE_BITS == 3 ? 3 : 2;
  UZU_CONST uint FINE_SLOTS = FINE_WORDS == 0 ? 1 : FINE_WORDS;

  static_assert(Tile::GROUP_LANES == 1, "tail-biting trellis lane owns whole states");
  static_assert(VALUES_PER_LANE == 16, "lane run must span one tile row");

  uint run[Tile::ROWS_PER_LANE][RUN_WORDS];
  uint fine[Tile::ROWS_PER_LANE][FINE_SLOTS];
  const device uint* tile_words[Tile::ROWS_PER_LANE];
  ushort raw_offset[Tile::ROWS_PER_LANE][RAW_WORDS];
  ushort fine_offset[Tile::ROWS_PER_LANE];
  uint shift[Tile::ROWS_PER_LANE];
  bool odd_row[Tile::ROWS_PER_LANE];

public:
  static METAL_FUNC TileSlice make(const device uint* codes, uint tile_row_words, uint row0, uint block_lane) {
    TileSlice slice;
    METAL_PRAGMA_UNROLL
    for (uint r = 0; r < Tile::ROWS_PER_LANE; ++r) {
      const uint row = row0 + r;
      const uint rr = row & 15u;
      slice.tile_words[r] = codes + (ulong)(row >> 4u) * (ulong)tile_row_words + (ulong)block_lane * (ulong)C::WORDS;
      const uint p0 = (4u * rr + 1u) * C::COARSE_BITS + 64u * C::COARSE_BITS - C::L;
      const uint first = p0 >> 5u;
      METAL_PRAGMA_UNROLL
      for (uint i = 0; i < RAW_WORDS; ++i) {
        slice.raw_offset[r][i] = ushort((first + i) % C::COARSE_WORDS);
      }
      slice.shift[r] = p0 & 31u;
      slice.odd_row[r] = (rr & 1u) != 0u;
      slice.fine_offset[r] = ushort(
          C::COARSE_WORDS + (C::FINE_BITS == 2   ? rr
                             : C::FINE_BITS == 3 ? 3u * (rr >> 1u)
                                                 : 2u * rr)
      );
    }
    return slice;
  }

  METAL_FUNC void load_weights() thread {
    METAL_PRAGMA_UNROLL
    for (uint r = 0; r < Tile::ROWS_PER_LANE; ++r) {
      const device uint* words = tile_words[r];
      uint raw[RAW_WORDS];
      METAL_PRAGMA_UNROLL
      for (uint i = 0; i < RAW_WORDS; ++i) {
        raw[i] = words[raw_offset[r][i]];
      }
      if constexpr (FINE_WORDS > 0) {
        METAL_PRAGMA_UNROLL
        for (uint i = 0; i < FINE_WORDS; ++i) {
          fine[r][i] = words[fine_offset[r] + i];
        }
      }
      METAL_PRAGMA_UNROLL
      for (uint i = 0; i < RUN_WORDS; ++i) {
        run[r][i] = uint((((ulong)raw[i] << 32) | (ulong)raw[i + 1]) >> (32u - shift[r]));
      }
    }
  }

  METAL_FUNC void advance() thread {
    METAL_PRAGMA_UNROLL
    for (uint r = 0; r < Tile::ROWS_PER_LANE; ++r) {
      tile_words[r] += BLOCK_LANES * C::WORDS;
    }
  }

  template <uint S>
  METAL_FUNC void words(thread uint (&values)[Tile::ROWS_PER_LANE]) const thread {
    constexpr uint BIT = S * C::COARSE_BITS;
    constexpr uint WORD = BIT >> 5u;
    constexpr uint OFFSET = BIT & 31u;
    static_assert(OFFSET == 0u || WORD + 1u < RUN_WORDS, "run too short for window");
    METAL_PRAGMA_UNROLL
    for (uint r = 0; r < Tile::ROWS_PER_LANE; ++r) {
      const uint window =
          OFFSET == 0u ? run[r][WORD] : (run[r][WORD] << OFFSET) | (run[r][WORD + 1u] >> (32u - OFFSET));
      const uint state = window >> (32u - C::L);
      if constexpr (C::FINE_BITS == 0) {
        values[r] = hash_word(state, S);
      } else {
        values[r] = split_word<C>(state, S, fine_bits<S>(r));
      }
    }
  }

private:
  template <uint S>
  METAL_FUNC uint fine_bits(uint r) const thread {
    if constexpr (C::FINE_BITS == 2) {
      return (fine[r][0] >> (2u * S)) & 0x03030303u;
    } else if constexpr (C::FINE_BITS == 4) {
      return (fine[r][S >> 1u] >> (4u * (S & 1u))) & 0x0F0F0F0Fu;
    } else {
      const uint u0 = fine[r][0], u1 = fine[r][1], u2 = fine[r][2];
      if constexpr (S < 2) {
        return ((odd_row[r] ? u2 : u0) >> (3u * S)) & 0x07070707u;
      } else if constexpr (S == 2) {
        return odd_row[r] ? (((u0 >> 6u) & 0x03030303u) | ((u1 >> 4u) & 0x04040404u)) : (u1 & 0x07070707u);
      } else {
        return odd_row[r] ? (((u1 >> 7u) & 0x01010101u) | ((u2 >> 5u) & 0x06060606u)) : ((u1 >> 3u) & 0x07070707u);
      }
    }
  }
};

template <uint CODE, typename Tile>
METAL_FUNC void gemv(
    const device uint* codes,
    const device half* scales,
    const device bfloat* a,
    const device float* activation_sums,
    device bfloat* d,
    uint in_vec_size,
    uint out_vec_size,
    uint output_row_stride,
    uint batch_size,
    float code_scale,
    threadgroup float* shared_results,
    uint input_tile_idx,
    uint output_tile_idx,
    uint simd_lane,
    uint simd_group
) {
  using namespace uzu::gemm;
  using C = Code<CODE>;
  using Slice = TileSlice<Tile, CODE>;
  // Summing `x` in the K loop wins for M < 4; from M >= 4 read precomputed `activation_sums`.
  constexpr bool READ_SUMS = Tile::INPUT_ROWS >= 4;
  const OutputTile<Tile, true> tile =
      OutputTile<Tile, true>::make(output_tile_idx, input_tile_idx, simd_group, simd_lane, out_vec_size);
  Slice slice = Slice::make(codes, (in_vec_size / 16u) * C::WORDS, tile.row0, tile.reduction_lane);

  const uint last_input_row = batch_size - 1u;
  const device bfloat* inputs[Tile::INPUT_ROWS];
  METAL_PRAGMA_UNROLL
  for (uint i = 0; i < Tile::INPUT_ROWS; ++i) {
    inputs[i] = a + min(tile.input_row + i, last_input_row) * in_vec_size;
  }

  float result[Tile::INPUT_ROWS][Tile::ROWS_PER_LANE] = {{0}};
  float x_sums[Tile::INPUT_ROWS] = {0};
  const uint blocks = in_vec_size / Slice::BLOCK_VALUES;
  uint column = tile.reduction_lane * Slice::VALUES_PER_LANE;
  for (uint block = 0; block < blocks; block++) {
    slice.load_weights();
    const_for_loop<0, int(Slice::STATES_PER_LANE), 1>([&](auto slot) UZU_ALWAYS_INLINE {
      constexpr uint S = uint(decltype(slot)::value);
      uint words[Tile::ROWS_PER_LANE];
      slice.template words<S>(words);
      float weights[Tile::ROWS_PER_LANE][V];
      METAL_PRAGMA_UNROLL
      for (uint r = 0; r < Tile::ROWS_PER_LANE; ++r) {
        const char4 levels = as_type<char4>(words[r]);
        METAL_PRAGMA_UNROLL
        for (uint c = 0; c < V; ++c) {
          weights[r][c] = float(levels[c]);
        }
      }
      METAL_PRAGMA_UNROLL
      for (uint i = 0; i < Tile::INPUT_ROWS; ++i) {
        const vec<bfloat, V> x = *reinterpret_cast<const device vec<bfloat, V>*>(inputs[i] + column + S * V);
        METAL_PRAGMA_UNROLL
        for (uint c = 0; c < V; ++c) {
          const float xf = float(x[c]);
          if constexpr (!READ_SUMS) {
            x_sums[i] += xf;
          }
          METAL_PRAGMA_UNROLL
          for (uint r = 0; r < Tile::ROWS_PER_LANE; ++r) {
            result[i][r] = fma(weights[r][c], xf, result[i][r]);
          }
        }
      }
    });
    slice.advance();
    column += Slice::BLOCK_VALUES;
  }

  constexpr float CENTRE_OFFSET = 128.0f - float(C::CENTRE256) / 256.0f;
  const uint chunks = in_vec_size / 32u;
  METAL_PRAGMA_UNROLL
  for (uint i = 0; i < Tile::INPUT_ROWS; ++i) {
    float centre;
    if constexpr (!READ_SUMS) {
      centre = CENTRE_OFFSET * x_sums[i];
    } else {
      const device float* row_sums = activation_sums + min(tile.input_row + i, last_input_row) * chunks;
      float sum = 0.0f;
      for (uint chunk = tile.simd_lane; chunk < chunks; chunk += 32u) {
        sum += row_sums[chunk];
      }
      sum = simd_sum(sum);
      centre = tile.reduction_lane == 0 ? CENTRE_OFFSET * sum : 0.0f;
    }
    METAL_PRAGMA_UNROLL
    for (uint r = 0; r < Tile::ROWS_PER_LANE; ++r) {
      result[i][r] += centre;
    }
  }

  METAL_PRAGMA_UNROLL
  for (uint r = 0; r < Tile::ROWS_PER_LANE; ++r) {
    const float scale = float(scales[tile.row0 + r]) * code_scale;
    METAL_PRAGMA_UNROLL
    for (uint i = 0; i < Tile::INPUT_ROWS; ++i) {
      result[i][r] *= scale;
    }
  }

  Reduce<Tile, true>::run(result, shared_results, tile);
  if (tile.reduction_lane != 0) {
    return;
  }
  METAL_PRAGMA_UNROLL
  for (uint i = 0; i < Tile::INPUT_ROWS; ++i) {
    const uint input_row = tile.input_row + i;
    if (input_row >= batch_size) {
      return;
    }
    METAL_PRAGMA_UNROLL
    for (uint r = 0; r < Tile::ROWS_PER_LANE; ++r) {
      d[input_row * output_row_stride + tile.row0 + r] = bfloat(result[i][r]);
    }
  }
}

} // namespace tail_biting_trellis
} // namespace uzu
