#pragma once

#include "../../common/integral_constant.h"
#include "../../common/nax.h"
#include "tail_biting_trellis_decode.h"

namespace uzu {
namespace tail_biting_trellis {

// MXU GEMV: one simdgroup per 16-row output tile, `PANELS` panels of 16 input rows. The MMAs sum over K, so K is
// permuted freely: each lane decodes whole tile rows `cell.x` and `cell.x + 8` of tile `t + cell.y / 4`, one step per
// MMA. The decode is exact in bf16 (`|q - 128| <= 128`); only the f32 summation order differs from the GEMV.

// Adds `sum_c (q[n, c] - 128) a[row_of(r)][c]` over tiles `t_begin .. t_end` (multiples of four) to `sums`.
template <uint CODE, uint PANELS, typename RowOf>
METAL_FUNC void mma_tiles(
    const device uint* codes,
    const device bfloat* a,
    RowOf row_of,
    uint in_vec_size,
    uint row0,
    uint t_begin,
    uint t_end,
    uint lane,
    thread F32x8 (&sums)[PANELS]
) {
  using C = Code<CODE>;
  using Row = TileRow<CODE>;
  const ushort2 cell = nax_16x16x16_element_coordinates(lane, 0);
  const uint window_tile = cell.y / 4u;
  const device uint* tile = codes + ((ulong)(row0 / 16u) * (in_vec_size / 16u) + t_begin + window_tile) * C::WORDS;
  const Row weight_rows[2] = {Row::make(cell.x), Row::make(cell.x + 8u)};
  const device bfloat* inputs[PANELS][2];
  for (uint p = 0; p < PANELS; p++) {
    for (uint h = 0; h < 2; h++) {
      inputs[p][h] = a + (ulong)row_of(16u * p + cell.x + 8u * h) * in_vec_size + 16u * window_tile;
    }
  }
  for (uint t = t_begin; t < t_end; t += 4u, tile += 4u * C::WORDS) {
    const typename Row::Run runs[2] = {weight_rows[0].load(tile), weight_rows[1].load(tile)};
    BF16x8 x[PANELS][2][2];
    for (uint p = 0; p < PANELS; p++) {
      for (uint h = 0; h < 2; h++) {
        x[p][h][0] = *reinterpret_cast<const device BF16x8*>(inputs[p][h] + 16u * t);
        x[p][h][1] = *reinterpret_cast<const device BF16x8*>(inputs[p][h] + 16u * t + 8u);
      }
    }
    const_for_loop<0, 4, 1>([&](auto step) UZU_ALWAYS_INLINE {
      constexpr uint J = decltype(step)::value;
      const char4 w0 = as_type<char4>(weight_rows[0].template word<J>(runs[0]));
      const char4 w1 = as_type<char4>(weight_rows[1].template word<J>(runs[1]));
      const BF16x8 w = BF16x8(BF16x4(float4(w0)), BF16x4(float4(w1)));
      for (uint p = 0; p < PANELS; p++) {
        const BF16x8 lo = x[p][0][J / 2u], hi = x[p][1][J / 2u];
        const BF16x8 a_fragment = J % 2u == 0u ? BF16x8(lo.lo, hi.lo) : BF16x8(lo.hi, hi.hi);
        sums[p] = fgemm16x16x16(a_fragment, w, sums[p]);
      }
    });
  }
}

// Stores `bf16(s_n * code_scale * (sums + (128 - centre) * sum(a[row_of(r)])))` for the lane's rows below `rows`.
template <uint CODE, uint PANELS, typename RowOf, typename Store>
METAL_FUNC void mma_store(
    const thread F32x8 (&sums)[PANELS],
    const device half* scales,
    float code_scale,
    const device float* activation_sums,
    RowOf row_of,
    Store store,
    uint in_vec_size,
    uint rows,
    uint row0,
    uint lane
) {
  using C = Code<CODE>;
  const ushort2 cell = nax_16x16x16_element_coordinates(lane, 0);
  static_assert(PANELS <= 2, "one input row per lane");
  constexpr float CENTRE_OFFSET = 128.0f - float(C::CENTRE256) / 256.0f;
  const uint sum_quads = in_vec_size / 128u;
  const device float4* row_sums = reinterpret_cast<const device float4*>(
      activation_sums + (ulong)row_of(min(lane, 16u * PANELS - 1u)) * 4u * sum_quads
  );
  float4 part = 0.0f;
  for (uint q = 0; q < sum_quads; q++) {
    part += row_sums[q];
  }
  const float total = part.x + part.y + part.z + part.w;
  float totals[PANELS][2];
  for (uint p = 0; p < PANELS; p++) {
    for (uint h = 0; h < 2; h++) {
      totals[p][h] = simd_shuffle(total, ushort(16u * p + cell.x + 8u * h));
    }
  }
  const uint output_row = row0 + cell.y;
  const float4 scale = float4(*reinterpret_cast<const device half4*>(scales + output_row)) * code_scale;
  for (uint p = 0; p < PANELS; p++) {
    for (uint h = 0; h < 2; h++) {
      const uint row = 16u * p + cell.x + 8u * h;
      if (row < rows) {
        store(row, output_row, BF16x4(((h ? sums[p].hi : sums[p].lo) + CENTRE_OFFSET * totals[p][h]) * scale));
      }
    }
  }
}

// `d[r] = W~ a[row_of(r)]` for `r < rows <= 16 PANELS`, one 16-row output tile.
template <uint CODE, uint PANELS, typename RowOf>
METAL_FUNC void mma_output_tile(
    const device uint* codes,
    const device half* scales,
    float code_scale,
    const device bfloat* a,
    const device float* activation_sums,
    RowOf row_of,
    device bfloat* d,
    uint in_vec_size,
    uint output_row_stride,
    uint rows,
    uint row0,
    uint lane
) {
  F32x8 sums[PANELS] = {};
  mma_tiles<CODE, PANELS>(codes, a, row_of, in_vec_size, row0, 0u, in_vec_size / 16u, lane, sums);
  mma_store<CODE, PANELS>(
      sums,
      scales,
      code_scale,
      activation_sums,
      row_of,
      [&](uint row, uint column, BF16x4 values) {
        *reinterpret_cast<device BF16x4*>(d + (ulong)row * output_row_stride + column) = values;
      },
      in_vec_size,
      rows,
      row0,
      lane
  );
}

} // namespace tail_biting_trellis
} // namespace uzu
