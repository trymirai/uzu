#pragma once

#include <metal_stdlib>
#include "../../../../common/defines.h"
#include "../../../../generated/trellis_tail_biting.h"

using namespace metal;

namespace uzu::gemm::trellis::tail_biting {
using namespace uzu::trellis_tail_biting;

static METAL_FUNC uint fine_six(uint x, uint y) { return ((x >> 6) & 0x03030303u) | ((y >> 4) & 0x04040404u); }
static METAL_FUNC uint fine_seven(uint y, uint z) { return ((y >> 7) & 0x01010101u) | ((z >> 5) & 0x06060606u); }

static METAL_FUNC uint fine_levels(const device uint* words, uint step, uint bits) {
  if (bits == 2)
    return (words[step / 4] >> (2 * (step % 4))) & 0x03030303u;
  if (bits == 4)
    return (words[step / 2] >> (4 * (step % 2))) & 0x0f0f0f0fu;

  // Six lanes fit in pairs. Lanes 6 and 7 use the two high bits of each byte.
  const device uint* group = words + 3 * (step / 8);
  uint lane = step % 8;
  if (lane == 6)
    return fine_six(group[0], group[1]);
  if (lane == 7)
    return fine_seven(group[1], group[2]);
  return (group[lane / 2] >> (3 * (lane % 2))) & 0x07070707u;
}

static METAL_FUNC uint refine(uint state, uint phase, uint coarse_bits, uint fine_bits, uint fine) {
  uint product = state * NIBBLES[phase];
  uint coarse = (product & 0x0f0f0f0fu) + ((product >> 4) & 0x0f0f0f0fu);
  if (coarse_bits == 8)
    coarse += (state * SECOND[phase]) & 0x0f0f0f0fu;
  if (fine_bits == 2)
    return coarse + 4 * fine;
  return 4 * coarse + (fine_bits == 3 ? 7 : 3) * fine;
}

static METAL_FUNC uint levels(const device uint* tile, uint step, uint coarse_bits, uint fine_bits) {
  uint width = coarse_bits <= 6 ? 24 : 32;
  uint path_bits = 64 * coarse_bits;
  uint start = ((step + 1) * coarse_bits + path_bits - width) % path_bits;
  uint word = start / 32, shift = start % 32;
  uint joined = tile[word] << shift;
  if (shift != 0)
    joined |= tile[(word + 1) % (2 * coarse_bits)] >> (32 - shift);
  uint state = joined >> (32 - width);
  uint phase = step % 4;
  if (fine_bits == 0) {
    uint h = state * HASH[phase];
    return (h & 0x87878787u) * 0x11u + h;
  }
  return refine(state, phase, coarse_bits, fine_bits, fine_levels(tile + 2 * coarse_bits, step, fine_bits));
}

struct Pair {
  const device uint* tile;
  uint prev;
  uint2 words;
  uint3 group;

  static METAL_FUNC Pair load(const device uint* tile, uint pair, uint fine_bits) {
    if (fine_bits != 3)
      return {tile, 0, 0, 0};
    const uint row = 2 * pair;
    return {
        tile,
        tile[(row + 15) % 16],
        *reinterpret_cast<const device uint2*>(tile + row),
        *reinterpret_cast<const device packed_uint3*>(tile + 16 + 3 * pair)
    };
  }

  METAL_FUNC uint2 decode_phase(uint pair, uint phase, uint coarse_bits, uint fine_bits) const {
    if (fine_bits != 3) {
      return uint2(
          levels(tile, 8 * pair + phase, coarse_bits, fine_bits),
          levels(tile, 8 * pair + 4 + phase, coarse_bits, fine_bits)
      );
    }
    const uint a0 = prev, b0 = words.x;
    const uint a1 = words.x, b1 = words.y;
    uint st0, st1, fn0, fn1;
    if (phase == 0) {
      st0 = (a0 << 8) | (b0 >> 24);
      st1 = (a1 << 8) | (b1 >> 24);
      fn0 = group.x & 0x07070707u;
      fn1 = group.z & 0x07070707u;
    } else if (phase == 1) {
      st0 = (a0 << 16) | (b0 >> 16);
      st1 = (a1 << 16) | (b1 >> 16);
      fn0 = (group.x >> 3) & 0x07070707u;
      fn1 = (group.z >> 3) & 0x07070707u;
    } else if (phase == 2) {
      st0 = (a0 << 24) | (b0 >> 8);
      st1 = (a1 << 24) | (b1 >> 8);
      fn0 = group.y & 0x07070707u;
      fn1 = fine_six(group.x, group.y);
    } else {
      st0 = b0;
      st1 = b1;
      fn0 = (group.y >> 3) & 0x07070707u;
      fn1 = fine_seven(group.y, group.z);
    }
    return uint2(refine(st0, phase, 8, 3, fn0), refine(st1, phase, 8, 3, fn1));
  }

  template <typename Store>
  METAL_FUNC void decode(uint pair, uint coarse_bits, uint fine_bits, Store store) const {
    if (fine_bits != 3) {
      METAL_PRAGMA_UNROLL
      for (uint i = 0; i < 8; ++i)
        store(i / 4, i % 4, levels(tile, 8 * pair + i, coarse_bits, fine_bits));
      return;
    }

    const uint fine[] = {
        group.x,
        group.x >> 3,
        group.y,
        group.y >> 3,
        group.z,
        group.z >> 3,
        fine_six(group.x, group.y),
        fine_seven(group.y, group.z)
    };
    METAL_PRAGMA_UNROLL
    for (uint slot = 0; slot < 2; ++slot) {
      const uint a = slot == 0 ? prev : words.x;
      const uint b = slot == 0 ? words.x : words.y;
      const uint states[] = {(a << 8) | (b >> 24), (a << 16) | (b >> 16), (a << 24) | (b >> 8), b};
      METAL_PRAGMA_UNROLL
      for (uint phase = 0; phase < 4; ++phase) {
        store(slot, phase, refine(states[phase], phase, 8, 3, fine[4 * slot + phase] & 0x07070707u));
      }
    }
  }
};
} // namespace uzu::gemm::trellis::tail_biting
