#pragma once

#include "../../common/integral_constant.h"
#include "../gemv/common/reduce.h"
#include "../gemv/common/tile.h"
#include "tail_biting_trellis_decode.h"

namespace uzu {
namespace tail_biting_trellis {

// One lane's tile row of each weight row; a K block is `BLOCK_LANES` adjacent tiles, one per lane.
template <typename Tile, uint CODE>
struct TileSlice {
  using C = Code<CODE>;
  using Row = TileRow<CODE>;

  UZU_CONST uint STATES_PER_LANE = 4;
  UZU_CONST uint VALUES_PER_LANE = STATES_PER_LANE * V;
  UZU_CONST uint BLOCK_LANES = Tile::REDUCTION_LANES * Tile::K_SPLIT;
  UZU_CONST uint BLOCK_VALUES = BLOCK_LANES * VALUES_PER_LANE;

  static_assert(Tile::GROUP_LANES == 1, "a tail-biting trellis lane owns whole states");
  static_assert(VALUES_PER_LANE == 16, "a lane's run is one tile row");

  Row rows[Tile::ROWS_PER_LANE];
  typename Row::Run runs[Tile::ROWS_PER_LANE];
  const device uint* tile_words[Tile::ROWS_PER_LANE];

  static METAL_FUNC TileSlice make(const device uint* codes, uint tile_row_words, uint row0, uint block_lane) {
    TileSlice slice;
    Tile::for_each_output_row([&](auto output_index) UZU_ALWAYS_INLINE {
      constexpr uint R = decltype(output_index)::value;
      const uint row = row0 + R;
      const device uint* tile_row = codes + (ulong)(row >> 4u) * (ulong)tile_row_words;
      slice.tile_words[R] = tile_row + (ulong)block_lane * (ulong)C::WORDS;
      slice.rows[R] = Row::make(row & 15u);
    });
    return slice;
  }

  METAL_FUNC void load_weights() thread {
    Tile::for_each_output_row([&](auto output_index) UZU_ALWAYS_INLINE {
      constexpr uint R = decltype(output_index)::value;
      runs[R] = rows[R].load(tile_words[R]);
    });
  }

  METAL_FUNC void advance() thread {
    Tile::for_each_output_row([&](auto output_index) UZU_ALWAYS_INLINE {
      constexpr uint R = decltype(output_index)::value;
      tile_words[R] += BLOCK_LANES * C::WORDS;
    });
  }

  template <uint S>
  METAL_FUNC void words(thread uint (&values)[Tile::ROWS_PER_LANE]) const thread {
    Tile::for_each_output_row([&](auto output_index) UZU_ALWAYS_INLINE {
      constexpr uint R = decltype(output_index)::value;
      values[R] = rows[R].template word<S>(runs[R]);
    });
  }
};

// `d[r][n] = s_n * code_scale * sum_c (q[n, c] - centre) * a[row_of(r)][c]` for one output tile.
template <uint CODE, typename Tile, typename RowOf>
METAL_FUNC void gemv(
    const device uint* codes,
    const device half* scales,
    const device bfloat* a,
    const device float* activation_sums,
    RowOf row_of,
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

  // Padding rows read the last real row; only the store is guarded.
  const uint last_input_row = batch_size - 1u;
  const device bfloat* inputs[Tile::INPUT_ROWS];
  Tile::for_each_input_row([&](auto input_index) UZU_ALWAYS_INLINE {
    constexpr uint I = decltype(input_index)::value;
    inputs[I] = a + (ulong)row_of(min(tile.input_row + I, last_input_row)) * in_vec_size;
  });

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
      Tile::for_each_output_row([&](auto output_index) UZU_ALWAYS_INLINE {
        constexpr uint R = decltype(output_index)::value;
        const char4 levels = as_type<char4>(words[R]);
        const_for_loop<0, int(V), 1>([&](auto c) UZU_ALWAYS_INLINE { weights[R][c.value] = float(levels[c.value]); });
      });
      Tile::for_each_input_row([&](auto input_index) UZU_ALWAYS_INLINE {
        constexpr uint I = decltype(input_index)::value;
        const vec<bfloat, V> x = *reinterpret_cast<const device vec<bfloat, V>*>(inputs[I] + column + S * V);
        if constexpr (!READ_SUMS) {
          const_for_loop<0, int(V), 1>([&](auto c) UZU_ALWAYS_INLINE { x_sums[I] += float(x[c.value]); });
        }
        Tile::for_each_output_row([&](auto output_index) UZU_ALWAYS_INLINE {
          constexpr uint R = decltype(output_index)::value;
          const_for_loop<0, int(V), 1>([&](auto c) UZU_ALWAYS_INLINE {
            result[I][R] = fma(weights[R][c.value], float(x[c.value]), result[I][R]);
          });
        });
      });
    });
    slice.advance();
    column += Slice::BLOCK_VALUES;
  }

  constexpr float CENTRE_OFFSET = 128.0f - float(C::CENTRE256) / 256.0f;
  if constexpr (!READ_SUMS) {
    Tile::for_each_input_row([&](auto input_index) UZU_ALWAYS_INLINE {
      constexpr uint I = decltype(input_index)::value;
      Tile::for_each_output_row([&](auto output_index) UZU_ALWAYS_INLINE {
        constexpr uint R = decltype(output_index)::value;
        result[I][R] += CENTRE_OFFSET * x_sums[I];
      });
    });
  } else {
    // Lane 0 of each reduction adds the row's centre term once.
    const uint chunks = in_vec_size / 32u;
    Tile::for_each_input_row([&](auto input_index) UZU_ALWAYS_INLINE {
      constexpr uint I = decltype(input_index)::value;
      const device float* row_sums = activation_sums + (ulong)row_of(min(tile.input_row + I, last_input_row)) * chunks;
      float sum = 0.0f;
      for (uint chunk = tile.simd_lane; chunk < chunks; chunk += 32u) {
        sum += row_sums[chunk];
      }
      sum = simd_sum(sum);
      const float centre = tile.reduction_lane == 0 ? CENTRE_OFFSET * sum : 0.0f;
      Tile::for_each_output_row([&](auto output_index) UZU_ALWAYS_INLINE {
        constexpr uint R = decltype(output_index)::value;
        result[I][R] += centre;
      });
    });
  }

  Tile::for_each_output_row([&](auto output_index) UZU_ALWAYS_INLINE {
    constexpr uint R = decltype(output_index)::value;
    const float scale = float(scales[tile.row0 + R]) * code_scale;
    Tile::for_each_input_row([&](auto input_index) UZU_ALWAYS_INLINE {
      constexpr uint I = decltype(input_index)::value;
      result[I][R] *= scale;
    });
  });

  Reduce<Tile, true>::run(result, shared_results, tile);
  if (tile.reduction_lane != 0) {
    return;
  }
  Tile::for_each_input_row([&](auto input_index) UZU_ALWAYS_INLINE {
    constexpr uint I = decltype(input_index)::value;
    const uint input_row = tile.input_row + I;
    if (input_row >= batch_size) {
      return;
    }
    Tile::for_each_output_row([&](auto output_index) UZU_ALWAYS_INLINE {
      constexpr uint R = decltype(output_index)::value;
      d[input_row * output_row_stride + tile.row0 + R] = bfloat(result[I][R]);
    });
  });
}

} // namespace tail_biting_trellis
} // namespace uzu
