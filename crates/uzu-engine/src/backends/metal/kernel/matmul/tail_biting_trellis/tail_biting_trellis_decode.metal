#include <metal_stdlib>
#include "../../common/dsl.h"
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
    const uint tile_index GROUPS(tiles),
    const uint step THREADS(64)
) {
  using C = tail_biting_trellis::Code<CODE>;
  const char4 levels = as_type<char4>(tail_biting_trellis::step_word<C>(codes + (ulong)tile_index * C::WORDS, step));
  const uint tiles_per_row = columns / 16u;
  const uint row = 16u * (tile_index / tiles_per_row) + step / 4u;
  const uint column = 16u * (tile_index % tiles_per_row) + 4u * (step % 4u);
  constexpr float CENTRE_OFFSET = 128.0f - float(C::CENTRE256) / 256.0f;
  const float scale = float(scales[row]);
  device bfloat* target = weights + (ulong)row * columns + column;
  for (uint c = 0; c < tail_biting_trellis::V; c++) {
    target[c] = bfloat((float(levels[c]) + CENTRE_OFFSET) * code_scale * scale);
  }
}
