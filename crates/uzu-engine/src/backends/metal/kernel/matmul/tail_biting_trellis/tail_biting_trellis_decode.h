#pragma once

#include <metal_stdlib>
#include "../../common/defines.h"

namespace uzu {
namespace tail_biting_trellis {

UZU_CONST uint V = 4;

// Nine codes in `TailBitingTrellisCode` order: 0..4 hash the coarse stream, 5..8 add uncoded fine bits.
template <uint CODE>
struct Code {
  static_assert(CODE < 9, "expected tail-biting trellis code in 0..9");
  UZU_CONST uint L = CODE < 2 || CODE == 5 ? 24 : 32;
  UZU_CONST uint COARSE_BITS = CODE == 0 ? 4 : CODE == 1 ? 6 : CODE == 3 ? 10 : CODE == 4 ? 12 : CODE == 5 ? 6 : 8;
  UZU_CONST uint FINE_BITS = CODE < 5 ? 0 : CODE < 7 ? 2 : CODE == 7 ? 3 : 4;
  UZU_CONST bool ONE_MULTIPLY = CODE == 5;
  UZU_CONST uint COARSE_SCALE = CODE < 7 ? 1 : 4;
  UZU_CONST uint FINE_SCALE = CODE < 7 ? 4 : CODE == 7 ? 7 : 3;
  UZU_CONST uint CENTRE256 = CODE < 5 ? 32347 : CODE == 5 ? 5376 : CODE == 6 ? 7296 : CODE == 7 ? 29312 : 28800;
  UZU_CONST uint COARSE_WORDS = 2 * COARSE_BITS;
  UZU_CONST uint WORDS = COARSE_WORDS + 8 * FINE_BITS;
};

constexpr constant uint HASH_MULTIPLIERS[4] = {0x229C08B7u, 0x1721C301u, 0x1CBE79B1u, 0xEF93FDEDu};
constexpr constant uint SPLIT_MULTIPLIERS_0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
constexpr constant uint SPLIT_MULTIPLIERS_1[4] = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};

// Returns four `int8(q - 128)` values packed little-endian; caller adds `(128 - centre) * sum(x)`.
METAL_FUNC uint hash_word(uint state, uint phase) {
  const uint r1 = state * HASH_MULTIPLIERS[phase];
  return ((r1 & 0x87878787u) * 0x11u + r1) ^ 0x80808080u;
}

template <typename C>
METAL_FUNC uint split_word(uint state, uint phase, uint fine) {
  const uint a = state * SPLIT_MULTIPLIERS_0[phase];
  uint coarse = (a & 0x0F0F0F0Fu) + ((a >> 4u) & 0x0F0F0F0Fu);
  if constexpr (!C::ONE_MULTIPLY) {
    coarse += (state * SPLIT_MULTIPLIERS_1[phase]) & 0x0F0F0F0Fu;
  }
  return (C::COARSE_SCALE * coarse + C::FINE_SCALE * fine) ^ 0x80808080u;
}

} // namespace tail_biting_trellis
} // namespace uzu
