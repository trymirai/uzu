#include "../../common/dsl.h"
#include "../../common/integral_constant.h"
#include "tail_biting_trellis_decode.h"

using namespace metal;
using namespace uzu;

template <uint CODE>
VARIANTS(CODE, 0, 1, 2, 3, 4, 5, 6, 7, 8)
KERNEL(TailBitingTrellisDecode)(
    const device uint* codes,
    const device half* scales,
    device bfloat* weights,
    const constant uint& columns,
    const constant uint& tiles,
    const constant float& code_scale,
    const uint group GROUPS(tiles.div_ceil(4)),
    const uint thread_index THREADS(64)
) {
  const uint tile_index = group * 4u + (thread_index >> 4u);
  if (tile_index >= tiles) {
    return;
  }
  using C = tail_biting_trellis::Code<CODE>;
  using Row = tail_biting_trellis::TileRow<CODE>;
  const uint rr = thread_index & 15u;
  const Row row = Row::make(rr);
  const auto run = row.load(codes + size_t(tile_index) * C::WORDS);
  const uint tiles_per_row = columns / 16u;
  const uint output_row = 16u * (tile_index / tiles_per_row) + rr;
  const uint output_column = 16u * (tile_index % tiles_per_row);
  const float scale = float(scales[output_row]);
  device bfloat* target = weights + size_t(output_row) * columns + output_column;
  const_for_loop<0, 4, 1>([&](auto slot) UZU_ALWAYS_INLINE {
    constexpr uint S = uint(decltype(slot)::value);
    const char4 levels = as_type<char4>(row.template word<S>(run));
    METAL_PRAGMA_UNROLL
    for (uint c = 0; c < tail_biting_trellis::V; c++) {
      target[S * tail_biting_trellis::V + c] = bfloat((float(levels[c]) + C::CENTRE_OFFSET) * code_scale * scale);
    }
  });
}
