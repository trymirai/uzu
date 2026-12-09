#pragma once

#include "../../common/integral_constant.h"
#include "../gemv/common/reduce.h"
#include "../gemv/common/tile.h"
#include "tail_biting_trellis_decode.h"

namespace uzu {
namespace tail_biting_trellis {

/// One lane's slice of a tail-biting trellis matrix: per weight row, the 16 values of one
/// TILE ROW, i.e. steps `4 rr .. 4 rr + 3` of one tile (`rr = row % 16`).
///
/// A K block is `BLOCK_LANES` adjacent tiles of each row, one per lane. `rr` is fixed for the
/// row, so the run's word offsets inside a tile and its shift are computed once
/// and one K block moves every row `BLOCK_LANES` tiles right.
///
/// The four states end at stream bits `(4 rr + S + 1) * COARSE_BITS`, so the run
/// starts `L` bits before the first. Only `rr = 0` wraps around the circular
/// stream, and only there does the run take the stream's last word first. The
/// stream is MSB-first, so the funnel shift normalizes the run to start at the
/// MSB of `run[0]`, and slot `S`'s state is the `L` bits at `S * COARSE_BITS`.
///
/// Split codes add the tile row's fine words: one for `f = 2`, the
/// three-word group `rr / 2` for `f = 3` (laid out differently for odd rows),
/// two for `f = 4`.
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

  static_assert(Tile::GROUP_LANES == 1, "a tail-biting trellis lane owns whole states");
  static_assert(VALUES_PER_LANE == 16, "a lane's run is one tile row");

  uint run[Tile::ROWS_PER_LANE][RUN_WORDS];
  uint fine[Tile::ROWS_PER_LANE][FINE_SLOTS];
  const device uint* tile_words[Tile::ROWS_PER_LANE];
  ushort raw_offset[Tile::ROWS_PER_LANE][RAW_WORDS];
  ushort fine_offset[Tile::ROWS_PER_LANE];
  uint shift[Tile::ROWS_PER_LANE];
  bool odd_row[Tile::ROWS_PER_LANE];

public:
  /// Weight rows `row0 ..`; `tile_row_words` is one row of tiles: `K / 16` tiles of the code's words.
  static METAL_FUNC TileSlice make(const device uint* codes, uint tile_row_words, uint row0, uint block_lane) {
    TileSlice slice;
    Tile::for_each_output_row([&](auto output_index) UZU_ALWAYS_INLINE {
      constexpr uint R = decltype(output_index)::value;
      const uint row = row0 + R;
      const uint rr = row & 15u;
      const device uint* tile_row = codes + (ulong)(row >> 4u) * (ulong)tile_row_words;
      slice.tile_words[R] = tile_row + (ulong)block_lane * (ulong)C::WORDS;
      // `p0` lifted by one whole stream, so `rr = 0` wraps to the last word.
      const uint p0 = (4u * rr + 1u) * C::COARSE_BITS + 64u * C::COARSE_BITS - C::L;
      const uint first = p0 >> 5u;
      const_for_loop<0, int(RAW_WORDS), 1>([&](auto i) UZU_ALWAYS_INLINE {
        slice.raw_offset[R][i.value] = ushort((first + uint(i.value)) % C::COARSE_WORDS);
      });
      slice.shift[R] = p0 & 31u;
      slice.odd_row[R] = (rr & 1u) != 0u;
      slice.fine_offset[R] = ushort(
          C::COARSE_WORDS + (C::FINE_BITS == 2   ? rr
                             : C::FINE_BITS == 3 ? 3u * (rr >> 1u)
                                                 : 2u * rr)
      );
    });
    return slice;
  }

  METAL_FUNC void load_weights() thread {
    Tile::for_each_output_row([&](auto output_index) UZU_ALWAYS_INLINE {
      constexpr uint R = decltype(output_index)::value;
      const device uint* words = tile_words[R];
      uint raw[RAW_WORDS];
      const_for_loop<0, int(RAW_WORDS), 1>([&](auto i)
                                               UZU_ALWAYS_INLINE { raw[i.value] = words[raw_offset[R][i.value]]; });
      const_for_loop<0, int(FINE_WORDS), 1>([&](auto i) UZU_ALWAYS_INLINE {
        fine[R][i.value] = words[fine_offset[R] + uint(i.value)];
      });
      // MSB-first: shift the run up by `shift`, pulling the next word's top
      // bits in below. `shift == 0` takes `raw[i]` whole.
      const_for_loop<0, int(RUN_WORDS), 1>([&](auto i) UZU_ALWAYS_INLINE {
        run[R][i.value] = uint((((ulong)raw[i.value] << 32) | (ulong)raw[i.value + 1]) >> (32u - shift[R]));
      });
    });
  }

  METAL_FUNC void advance() thread {
    Tile::for_each_output_row([&](auto output_index) UZU_ALWAYS_INLINE {
      constexpr uint R = decltype(output_index)::value;
      tile_words[R] += BLOCK_LANES * C::WORDS;
    });
  }

  /// Slot `S`'s four values of each row, as int8 `q - 128` packed little-endian.
  template <uint S>
  METAL_FUNC void words(thread uint (&values)[Tile::ROWS_PER_LANE]) const thread {
    constexpr uint BIT = S * C::COARSE_BITS;
    constexpr uint WORD = BIT >> 5u;
    constexpr uint OFFSET = BIT & 31u;
    static_assert(OFFSET == 0u || WORD + 1u < RUN_WORDS, "run is too short for its last window");
    Tile::for_each_output_row([&](auto output_index) UZU_ALWAYS_INLINE {
      constexpr uint R = decltype(output_index)::value;
      uint window;
      if constexpr (OFFSET == 0u) {
        window = run[R][WORD];
      } else {
        window = (run[R][WORD] << OFFSET) | (run[R][WORD + 1u] >> (32u - OFFSET));
      }
      const uint state = window >> (32u - C::L);
      if constexpr (C::FINE_BITS == 0) {
        values[R] = hash_word(state, S);
      } else {
        values[R] = split_word<C>(state, S, fine_bits<S>(R));
      }
    });
  }

private:
  /// Fine bits of step `4 rr + S`, one byte lane per value.
  template <uint S>
  METAL_FUNC uint fine_bits(uint R) const thread {
    if constexpr (C::FINE_BITS == 2) {
      return (fine[R][0] >> (2u * S)) & 0x03030303u;
    } else if constexpr (C::FINE_BITS == 4) {
      return (fine[R][S >> 1u] >> (4u * (S & 1u))) & 0x0F0F0F0Fu;
    } else {
      // `f = 3`: an even tile row holds group steps 0..3, an odd one 4..7.
      const uint u0 = fine[R][0], u1 = fine[R][1], u2 = fine[R][2];
      uint even, odd;
      if constexpr (S == 0) {
        even = u0 & 0x07070707u;
        odd = u2 & 0x07070707u;
      } else if constexpr (S == 1) {
        even = (u0 >> 3u) & 0x07070707u;
        odd = (u2 >> 3u) & 0x07070707u;
      } else if constexpr (S == 2) {
        even = u1 & 0x07070707u;
        odd = ((u0 >> 6u) & 0x03030303u) | ((u1 >> 4u) & 0x04040404u);
      } else {
        even = (u1 >> 3u) & 0x07070707u;
        odd = ((u1 >> 7u) & 0x01010101u) | ((u2 >> 5u) & 0x06060606u);
      }
      return odd_row[R] ? odd : even;
    }
  }
};

/// The body of the tail-biting trellis GEMV kernels: output rows `tile.row0 ..` of one output tile times up to
/// `Tile::INPUT_ROWS` activation rows, `d[r][n] = s_n * code_scale * sum_c (q[n, c] - centre) * a[r][c]`. See
/// `tail_biting_trellis_gemv.metal` for the centre term and the geometries.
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
  // Measured at Qwen4 shapes: summing `x` in the K loop wins below four input rows; from four, reading the input
  // rotation's `activation_sums` instead (summing `x` costs up to 25% at eight rows).
  constexpr bool READ_SUMS = Tile::INPUT_ROWS >= 4;
  const OutputTile<Tile, true> tile =
      OutputTile<Tile, true>::make(output_tile_idx, input_tile_idx, simd_group, simd_lane, out_vec_size);
  Slice slice = Slice::make(codes, (in_vec_size / 16u) * C::WORDS, tile.row0, tile.reduction_lane);

  // Padding batch slots read the last real row rather than branching: the
  // decode is already paid, so their arithmetic is free and only the store is
  // guarded.
  const uint last_input_row = batch_size - 1u;
  const device bfloat* inputs[Tile::INPUT_ROWS];
  Tile::for_each_input_row([&](auto input_index) UZU_ALWAYS_INLINE {
    constexpr uint I = decltype(input_index)::value;
    inputs[I] = a + min(tile.input_row + I, last_input_row) * in_vec_size;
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
    // Each lane summed the `x` it loaded; the reduction covers the whole row.
    Tile::for_each_input_row([&](auto input_index) UZU_ALWAYS_INLINE {
      constexpr uint I = decltype(input_index)::value;
      Tile::for_each_output_row([&](auto output_index) UZU_ALWAYS_INLINE {
        constexpr uint R = decltype(output_index)::value;
        result[I][R] += CENTRE_OFFSET * x_sums[I];
      });
    });
  } else {
    // The simdgroup shares its input rows, so its 32 lanes sum each row's sums
    // together; lane 0 of each reduction adds them, and the reduction carries
    // that into the output.
    const uint chunks = in_vec_size / 32u;
    Tile::for_each_input_row([&](auto input_index) UZU_ALWAYS_INLINE {
      constexpr uint I = decltype(input_index)::value;
      const device float* row_sums = activation_sums + min(tile.input_row + I, last_input_row) * chunks;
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

  // One scale per row: the K loop accumulated the raw integer dot product.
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
