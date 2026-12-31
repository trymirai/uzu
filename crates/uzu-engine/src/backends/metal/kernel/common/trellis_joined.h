#pragma once

#include <metal_stdlib>
#include "defines.h"
#include "../generated/trellis_joined.h"

using namespace metal;

namespace uzu::trellis_joined {

static METAL_FUNC uint2 coarse_levels(uint2 state, uint phase) {
  const uint2 x = state * uint2(FIRST[phase], FIRST[phase + 4]);
  // 9 x + 25 (x & 0x99999999) + 12
  const uint2 high = x & 0x99999999u;
  const uint2 sum = x + high;
  return sum + ((sum + (high << 1)) << 3) + 12;
}

static METAL_FUNC uint2 fine_levels(uint2 state, uint phase, uint2 free) {
  const uint2 x = state * uint2(FIRST[phase], FIRST[phase + 4]);
  const uint2 y = state * uint2(SECOND[phase], SECOND[phase + 4]);
  // Each byte adds the five low bits of both products and four times their three high bits.
  const uint2 high = ((x >> 3) & 0x1c1c1c1cu) + ((y >> 3) & 0x1c1c1c1cu);
  return (x - (high << 3)) + (y + high) + free;
}

// SIMD lanes of a 16-row slab, in cooperative-matrix order: eight row pairs by four K tiles.
struct PairLane {
  uint pair, tile;

  static METAL_FUNC PairLane from(uint lane) {
    return {((lane >> 2) & 4) | ((lane >> 1) & 3), ((lane >> 2) & 2) | (lane & 1)};
  }

  // The lane of the pair before this one in the run. Lane 0 gets the last one, which precedes its next pair.
  METAL_FUNC ushort previous() const {
    const uint before = (8 * tile + pair + 31) % 32;
    const uint before_pair = before % 8;
    const uint before_tile = before / 8;
    return ((before_pair & 4) << 2) | ((before_tile & 2) << 2) | ((before_pair & 3) << 1) | (before_tile & 1);
  }
};

// Two rows of one tile. A run crosses all pairs of a tile, then the next tile along the inputs.
struct Pair {
  // One history: the 32 bits before the pair, then its 80 bits.
  // Two histories: bits that quartets 0 to 3 and 4 to 7 reach with equal shifts, one lane per history.
  uint4 path;
  uint3 free;

  // What a pair leaves for the next one: the word before it for one history, the 16 newest bits of each of two.
  static METAL_FUNC uint last_bits(const device uint* tile, uint pair, uint coarse_bits, uint fine_bits) {
    if (has_one_history(coarse_bits, fine_bits))
      return tile[5 * (pair + 1) / 2 - 1];
    if (coarse_bits == 6)
      return tile[pair];
    const uint2 words = reinterpret_cast<const device uint2*>(tile)[pair];
    return (words.x & 0xffff) | (words.y << 16);
  }

  // `before`: the last bits of the pair before this one, zero at the start of the run.
  static METAL_FUNC Pair load(const device uint* tile, uint pair, uint before, uint coarse_bits, uint fine_bits) {
    if (has_one_history(coarse_bits, fine_bits)) {
      const device uint* words = tile + 5 * pair / 2;
      const uint4 path(before, words[0], words[1], words[2]);
      return {pair % 2 == 0 ? path : (path << 16) | uint4(path.yzw >> 16, 0), 0};
    }
    const device uint* free = tile + 2 * coarse_bits + fine_bits * pair;
    const uint3 free_words(
        fine_bits == 0 ? 0 : free[0],
        fine_bits <= 1 ? 0 : free[1],
        fine_bits <= 2 ? 0 : free[2]
    );
    const uint2 old = uint2(as_type<ushort2>(before));
    if (coarse_bits == 6) {
      const uint lead = reinterpret_cast<const device ushort*>(tile + 8)[pair];
      const uint2 bits = uint2(as_type<ushort2>(tile[pair])) | (uint2(lead >> 8, lead & 0xff) << 16);
      return {uint4((old << 12) | (bits >> 12), (old << 24) | bits), free_words};
    }
    const uint2 bits = reinterpret_cast<const device uint2*>(tile)[pair];
    if (coarse_bits == 8)
      return {uint4((old << 16) | (bits >> 16), bits), free_words};
    if (coarse_bits == 10) {
      const uint lead = reinterpret_cast<const device ushort*>(tile + 16)[pair];
      return {uint4((old << 20) | (uint2(lead >> 8, lead & 0xff) << 12) | (bits >> 20), bits), free_words};
    }
    return {uint4((old << 16) | uint2(as_type<ushort2>(tile[16 + pair])), bits), free_words};
  }

  // The last bits of the pair before `pair`, from memory.
  static METAL_FUNC uint bits_before(
      const device uint* tile,
      uint pair,
      bool first_tile,
      uint coarse_bits,
      uint fine_bits
  ) {
    if (pair != 0)
      return last_bits(tile, pair - 1, coarse_bits, fine_bits);
    return first_tile ? 0 : last_bits(tile - (2 * coarse_bits + 8 * fine_bits), 7, coarse_bits, fine_bits);
  }

  METAL_FUNC uint2 one_history_states(uint phase) const {
    if (phase == 0)
      return (uint2(path.x, path.y) << uint2(10, 18)) | (uint2(path.y, path.z) >> uint2(22, 14));
    if (phase == 1)
      return (uint2(path.x, path.y) << uint2(20, 28)) | (uint2(path.y, path.z) >> uint2(12, 4));
    if (phase == 2)
      return (uint2(path.x, path.z) << uint2(30, 6)) | (uint2(path.y, path.w) >> uint2(2, 26));
    return (path.yz << uint2(8, 16)) | (path.zw >> uint2(24, 16));
  }

  METAL_FUNC uint2 two_history_states(uint phase, uint coarse_bits) const {
    uint4 window = path;
    uint shift = coarse_bits / 2 * (3 - phase);
    if (coarse_bits == 12) {
      const uint4 shifted((path.xy << 8) | (path.zw >> 24), path.zw);
      window = phase < 2 ? uint4(path.xy, (path.xy << 24) | (path.zw >> 8)) : shifted;
      shift = phase < 2 ? 10 - 6 * phase : 18 - 6 * phase;
    }
    const ushort4 histories = ushort4(window >> shift);
    return phase % 2 == 0 ? uint2(as_type<uint>(histories.xy), as_type<uint>(histories.zw))
                          : uint2(as_type<uint>(histories.yx), as_type<uint>(histories.wz));
  }

  METAL_FUNC uint2 free_levels(uint phase, uint fine_bits) const {
    if (fine_bits == 1)
      return ((uint2(free.x) >> uint2(phase, phase + 4)) & 0x01010101u) << 4;
    if (fine_bits == 2)
      return ((free.xy >> (2 * phase)) & 0x03030303u) << 3;
    if (phase < 2)
      return (free.xz >> (3 * phase)) & 0x1c1c1c1cu;
    if (phase == 2)
      return uint2(free.y & 0x1c1c1c1cu, ((free.x & 0x03030303u) << 2) + ((free.z & 0x01010101u) << 4));
    return uint2((free.y >> 3) & 0x1c1c1c1cu, ((free.y & 0x03030303u) << 2) + ((free.z & 0x02020202u) << 3));
  }

  // Quartets `phase` and `phase + 4`: the same four inputs of both rows.
  METAL_FUNC uint2 decode_phase(uint phase, uint coarse_bits, uint fine_bits) const {
    if (has_one_history(coarse_bits, fine_bits))
      return coarse_levels(one_history_states(phase), phase);
    const uint2 state = two_history_states(phase, coarse_bits);
    return fine_bits == 0 ? coarse_levels(state, phase) : fine_levels(state, phase, free_levels(phase, fine_bits));
  }

  static METAL_FUNC bool has_one_history(uint coarse_bits, uint fine_bits) {
    return coarse_bits == 10 && fine_bits == 0;
  }
};

} // namespace uzu::trellis_joined
