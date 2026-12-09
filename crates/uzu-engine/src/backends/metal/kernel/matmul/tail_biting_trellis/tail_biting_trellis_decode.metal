#include <metal_stdlib>
#include "../../common/dsl.h"
#include "tail_biting_trellis_decode.h"

using namespace metal;
using namespace uzu;

namespace {

/// Step `t`'s state: the `L` stream bits that end just before bit
/// `(t + 1) * COARSE_BITS` of the tile's circular MSB-first coarse stream.
template <typename C>
METAL_FUNC uint step_state(const device uint* tile, uint t) {
  constexpr uint STREAM_BITS = 64u * C::COARSE_BITS;
  const uint start = ((t + 1u) * C::COARSE_BITS + STREAM_BITS - C::L) % STREAM_BITS;
  const uint word = start >> 5u;
  const uint shift = start & 31u;
  const uint high = tile[word];
  const uint low = tile[(word + 1u) % C::COARSE_WORDS];
  const uint joined = shift == 0u ? high : (high << shift) | (low >> (32u - shift));
  return joined >> (32u - C::L);
}

/// Step `t`'s fine bits, one byte lane per value.
template <typename C>
METAL_FUNC uint step_fine(const device uint* tile, uint t) {
  const device uint* fine = tile + C::COARSE_WORDS;
  if constexpr (C::FINE_BITS == 2) {
    return (fine[t >> 2u] >> (2u * (t & 3u))) & 0x03030303u;
  } else if constexpr (C::FINE_BITS == 4) {
    return (fine[t >> 1u] >> (4u * (t & 1u))) & 0x0F0F0F0Fu;
  } else {
    const uint u0 = fine[3u * (t >> 3u)], u1 = fine[3u * (t >> 3u) + 1u], u2 = fine[3u * (t >> 3u) + 2u];
    switch (t & 7u) {
    case 0:
      return u0 & 0x07070707u;
    case 1:
      return (u0 >> 3u) & 0x07070707u;
    case 2:
      return u1 & 0x07070707u;
    case 3:
      return (u1 >> 3u) & 0x07070707u;
    case 4:
      return u2 & 0x07070707u;
    case 5:
      return (u2 >> 3u) & 0x07070707u;
    case 6:
      return ((u0 >> 6u) & 0x03030303u) | ((u1 >> 4u) & 0x04040404u);
    default:
      return ((u1 >> 7u) & 0x01010101u) | ((u2 >> 5u) & 0x06060606u);
    }
  }
}

} // namespace

// The stored-basis weights of a tail-biting trellis matrix, `[rows, columns]` bf16:
// `((q - centre) * code_scale) * row_scale`. One thread decodes one step (four values).
template <uint CODE>
VARIANTS(CODE, 0, 1, 2, 3, 4, 5, 6)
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
  const device uint* tile = codes + (ulong)tile_index * C::WORDS;
  const uint state = step_state<C>(tile, step);
  uint word;
  if constexpr (C::FINE_BITS == 0) {
    word = tail_biting_trellis::hash_word(state, step & 3u);
  } else {
    word = tail_biting_trellis::split_word<C>(state, step & 3u, step_fine<C>(tile, step));
  }
  const char4 levels = as_type<char4>(word);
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
