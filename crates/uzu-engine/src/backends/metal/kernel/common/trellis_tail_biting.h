#pragma once

#include <metal_stdlib>
#include "defines.h"
#include "../generated/trellis_tail_biting.h"

using namespace metal;

namespace uzu::trellis_tail_biting {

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

static METAL_FUNC uint coarse_hash(uint state, uint phase) {
  uint h = state * HASH[phase];
  return (h & 0x87878787u) * 0x11u + h;
}

static METAL_FUNC uint levels(const device uint* tile, uint step, uint coarse_bits, uint fine_bits) {
  uint width = coarse_bits <= 6u ? 24u : 32u;
  uint n_words = 2u * coarse_bits;
  int raw = int((step + 1u) * coarse_bits) - int(width);
  uint start = raw < 0 ? uint(raw + int(64u * coarse_bits)) : uint(raw);
  uint word = start >> 5u, shift = start & 31u;
  uint joined = tile[word] << shift;
  if (shift != 0u) {
    uint next_word = word + 1u;
    if (next_word == n_words)
      next_word = 0u;
    joined |= tile[next_word] >> (32u - shift);
  }
  uint state = joined >> (32u - width);
  uint phase = step & 3u;
  if (fine_bits == 0u)
    return coarse_hash(state, phase);
  return refine(state, phase, coarse_bits, fine_bits, fine_levels(tile + n_words, step, fine_bits));
}

// Fast 3-word register window for coarse_bits == 8, fine_bits == 0 (2.0 bpw, 16 uints = 64B/tile).
// Each of the 8 pair lanes loads 2 non-overlapping uints and shuffles prev from (pair-1)&7.
struct Coarse8Pair {
  static constant constexpr uint WORDS = 16u;
  uint prev;
  uint2 words;

  template <typename LoadU1, typename LoadU2>
  static METAL_FUNC uint2 load_raw(const device uint* tile, uint pair, LoadU1, LoadU2 load_u2) {
    return load_u2(tile + 2u * pair);
  }

  static METAL_FUNC Coarse8Pair from_raw(uint2 words, uint, uint prev_lane) {
    return {simd_shuffle(words.y, prev_lane), words};
  }

  METAL_FUNC uint2 decode_phase(uint phase) const {
    const uint a0 = prev, b0 = words.x;
    const uint a1 = words.x, b1 = words.y;
    uint st0, st1;
    if (phase == 0u) {
      st0 = (a0 << 8u) | (b0 >> 24u);
      st1 = (a1 << 8u) | (b1 >> 24u);
    } else if (phase == 1u) {
      st0 = (a0 << 16u) | (b0 >> 16u);
      st1 = (a1 << 16u) | (b1 >> 16u);
    } else if (phase == 2u) {
      st0 = (a0 << 24u) | (b0 >> 8u);
      st1 = (a1 << 24u) | (b1 >> 8u);
    } else {
      st0 = b0;
      st1 = b1;
    }
    return uint2(coarse_hash(st0, phase), coarse_hash(st1, phase));
  }
};

// Fast 4-word register window for coarse_bits == 10, fine_bits == 0 (2.5 bpw, 20 uints = 80B/tile).
// Even pairs load 3 uints, odd pairs load 2 uints (zero overlap across the 8 pair lanes).
struct Coarse10Pair {
  static constant constexpr uint WORDS = 20u;
  uint4 w;
  bool odd;

  template <typename LoadU1, typename LoadU2>
  static METAL_FUNC uint3 load_raw(const device uint* tile, uint pair, LoadU1 load_u1, LoadU2) {
    const bool odd = (pair & 1u) != 0u;
    const uint base = (pair >> 1u) * 5u + (odd ? 3u : 0u);
    return uint3(load_u1(tile + base), load_u1(tile + base + 1u), odd ? 0u : load_u1(tile + base + 2u));
  }

  static METAL_FUNC Coarse10Pair from_raw(uint3 r, uint pair, uint prev_lane) {
    const bool odd = (pair & 1u) != 0u;
    const uint prev_b = simd_shuffle(r.y, prev_lane);
    const uint prev_c = simd_shuffle(r.z, prev_lane);
    return {odd ? uint4(prev_b, prev_c, r.x, r.y) : uint4(prev_b, r.x, r.y, r.z), odd};
  }

  METAL_FUNC uint2 decode_phase(uint phase) const {
    uint st0, st1;
    if (!odd) {
      // off0 = 10: rel = {10, 20, 30, 40, 50, 60, 70, 80}
      if (phase == 0u) {
        st0 = (w.x << 10u) | (w.y >> 22u);
        st1 = (w.y << 18u) | (w.z >> 14u);
      } else if (phase == 1u) {
        st0 = (w.x << 20u) | (w.y >> 12u);
        st1 = (w.y << 28u) | (w.z >> 4u);
      } else if (phase == 2u) {
        st0 = (w.x << 30u) | (w.y >> 2u);
        st1 = (w.z << 6u) | (w.w >> 26u);
      } else {
        st0 = (w.y << 8u) | (w.z >> 24u);
        st1 = (w.z << 16u) | (w.w >> 16u);
      }
    } else {
      // off0 = 26: rel = {26, 36, 46, 56, 66, 76, 86, 96}
      if (phase == 0u) {
        st0 = (w.x << 26u) | (w.y >> 6u);
        st1 = (w.z << 2u) | (w.w >> 30u);
      } else if (phase == 1u) {
        st0 = (w.y << 4u) | (w.z >> 28u);
        st1 = (w.z << 12u) | (w.w >> 20u);
      } else if (phase == 2u) {
        st0 = (w.y << 14u) | (w.z >> 18u);
        st1 = (w.z << 22u) | (w.w >> 10u);
      } else {
        st0 = (w.y << 24u) | (w.z >> 8u);
        st1 = w.w;
      }
    }
    return uint2(coarse_hash(st0, phase), coarse_hash(st1, phase));
  }
};

// Fast 4-word register window for coarse_bits == 12, fine_bits == 0 (3.0 bpw, 24 uints = 96B/tile).
// Each of the 8 pair lanes loads 3 non-overlapping uints and shuffles prev from (pair-1)&7.
struct Coarse12Pair {
  static constant constexpr uint WORDS = 24u;
  uint4 w;

  template <typename LoadU1, typename LoadU2>
  static METAL_FUNC uint3 load_raw(const device uint* tile, uint pair, LoadU1 load_u1, LoadU2) {
    const uint base = 3u * pair;
    return uint3(load_u1(tile + base), load_u1(tile + base + 1u), load_u1(tile + base + 2u));
  }

  static METAL_FUNC Coarse12Pair from_raw(uint3 r, uint, uint prev_lane) {
    return {uint4(simd_shuffle(r.z, prev_lane), r.x, r.y, r.z)};
  }

  METAL_FUNC uint2 decode_phase(uint phase) const {
    // off0 = 12: rel = {12, 24, 36, 48, 60, 72, 84, 96}
    uint st0, st1;
    if (phase == 0u) {
      st0 = (w.x << 12u) | (w.y >> 20u);
      st1 = (w.y << 28u) | (w.z >> 4u);
    } else if (phase == 1u) {
      st0 = (w.x << 24u) | (w.y >> 8u);
      st1 = (w.z << 8u) | (w.w >> 24u);
    } else if (phase == 2u) {
      st0 = (w.y << 4u) | (w.z >> 28u);
      st1 = (w.z << 20u) | (w.w >> 12u);
    } else {
      st0 = (w.y << 16u) | (w.z >> 16u);
      st1 = w.w;
    }
    return uint2(coarse_hash(st0, phase), coarse_hash(st1, phase));
  }
};

// Fast 2-word register window for coarse_bits == 4, fine_bits == 0 (1.0 bpw, 8 uints = 32B/tile).
// Each of the 8 pair lanes loads 1 uint and shuffles prev from (pair-1)&7. States are 24 bits wide.
struct Coarse4Pair {
  static constant constexpr uint WORDS = 8u;
  uint prev, word;

  template <typename LoadU1, typename LoadU2>
  static METAL_FUNC uint load_raw(const device uint* tile, uint pair, LoadU1 load_u1, LoadU2) {
    return load_u1(tile + pair);
  }

  static METAL_FUNC Coarse4Pair from_raw(uint word, uint, uint prev_lane) {
    return {simd_shuffle(word, prev_lane), word};
  }

  METAL_FUNC uint2 decode_phase(uint phase) const {
    const uint end = 4u * (phase + 1u);
    const uint st0 = (prev << end) | (word >> (32u - end));
    const uint st1 = phase == 3u ? word : (prev << (end + 16u)) | (word >> (16u - end));
    return uint2(coarse_hash(st0 & 0x00ffffffu, phase), coarse_hash(st1 & 0x00ffffffu, phase));
  }
};

// Fast 3-word register window for coarse_bits == 6, fine_bits == 0 (1.5 bpw, 12 uints = 48B/tile).
// Even pairs load 2 uints, odd pairs load 1 uint. States are 24 bits wide.
struct Coarse6Pair {
  static constant constexpr uint WORDS = 12u;
  uint3 c;
  bool odd;

  template <typename LoadU1, typename LoadU2>
  static METAL_FUNC uint2 load_raw(const device uint* tile, uint pair, LoadU1 load_u1, LoadU2) {
    const bool odd = (pair & 1u) != 0u;
    const uint base = (pair >> 1u) * 3u + (odd ? 2u : 0u);
    return uint2(load_u1(tile + base), odd ? 0u : load_u1(tile + base + 1u));
  }

  static METAL_FUNC Coarse6Pair from_raw(uint2 r, uint pair, uint prev_lane) {
    const bool odd = (pair & 1u) != 0u;
    const uint prev_a = simd_shuffle(r.x, prev_lane);
    const uint prev_b = simd_shuffle(r.y, prev_lane);
    return {odd ? uint3(prev_a, prev_b, r.x) : uint3(prev_a, r.x, r.y), odd};
  }

  METAL_FUNC uint2 states(uint phase) const {
    uint st0, st1;
    if (!odd) {
      if (phase == 0u) {
        st0 = ((c.x << 14u) | (c.y >> 18u)) >> 8u;
        st1 = ((c.y << 6u) | (c.z >> 26u)) >> 8u;
      } else if (phase == 1u) {
        st0 = ((c.x << 20u) | (c.y >> 12u)) >> 8u;
        st1 = ((c.y << 12u) | (c.z >> 20u)) >> 8u;
      } else if (phase == 2u) {
        st0 = ((c.x << 26u) | (c.y >> 6u)) >> 8u;
        st1 = ((c.y << 18u) | (c.z >> 14u)) >> 8u;
      } else {
        st0 = c.y >> 8u;
        st1 = ((c.y << 24u) | (c.z >> 8u)) >> 8u;
      }
    } else {
      if (phase == 0u) {
        st0 = ((c.x << 30u) | (c.y >> 2u)) >> 8u;
        st1 = ((c.y << 22u) | (c.z >> 10u)) >> 8u;
      } else if (phase == 1u) {
        st0 = ((c.y << 4u) | (c.z >> 28u)) >> 8u;
        st1 = ((c.y << 28u) | (c.z >> 4u)) >> 8u;
      } else if (phase == 2u) {
        st0 = ((c.y << 10u) | (c.z >> 22u)) >> 8u;
        st1 = (c.z << 2u) >> 8u;
      } else {
        st0 = ((c.y << 16u) | (c.z >> 16u)) >> 8u;
        st1 = c.z & 0x00ffffffu;
      }
    }
    return uint2(st0, st1);
  }

  METAL_FUNC uint2 decode_phase(uint phase) const {
    const uint2 st = states(phase);
    return uint2(coarse_hash(st.x, phase), coarse_hash(st.y, phase));
  }
};

// Coarse6Pair plus 2 fine bits per level (3.5 bpw, 28 uints = 112B/tile): each pair also loads 2 fine uints.
struct Fine2C6Pair {
  static constant constexpr uint WORDS = 28u;
  Coarse6Pair coarse;
  uint2 f;

  struct Raw {
    uint2 coarse;
    uint2 fine;
  };

  template <typename LoadU1, typename LoadU2>
  static METAL_FUNC Raw load_raw(const device uint* tile, uint pair, LoadU1 load_u1, LoadU2 load_u2) {
    const uint fbase = 12u + 2u * pair;
    return {
        Coarse6Pair::load_raw(tile, pair, load_u1, load_u2),
        uint2(load_u1(tile + fbase), load_u1(tile + fbase + 1u))
    };
  }

  static METAL_FUNC Fine2C6Pair from_raw(Raw r, uint pair, uint prev_lane) {
    return {Coarse6Pair::from_raw(r.coarse, pair, prev_lane), r.fine};
  }

  METAL_FUNC uint2 decode_phase(uint phase) const {
    const uint2 st = coarse.states(phase);
    const uint2 fine = (f >> (2u * phase)) & 0x03030303u;
    return uint2(refine(st.x, phase, 6u, 2u, fine.x), refine(st.y, phase, 6u, 2u, fine.y));
  }
};

// Fast non-overlapping register window for coarse_bits == 8, fine_bits == 3 (5.0 bpw, 40 uints = 160B/tile).
// Each of the 8 pair lanes loads 2 coarse uints + 3 fine uints and shuffles prev from (pair-1)&7.
struct Fine3Pair {
  static constant constexpr uint WORDS = 40u;
  uint prev;
  uint2 words;
  uint3 group;

  struct Raw {
    uint2 words;
    uint3 group;
  };

  template <typename LoadU1, typename LoadU2>
  static METAL_FUNC Raw load_raw(const device uint* tile, uint pair, LoadU1 load_u1, LoadU2 load_u2) {
    const uint2 words = load_u2(tile + 2u * pair);
    const uint fbase = 16u + 3u * pair;
    const uint3 group(load_u1(tile + fbase), load_u1(tile + fbase + 1u), load_u1(tile + fbase + 2u));
    return {words, group};
  }

  static METAL_FUNC Fine3Pair from_raw(Raw r, uint, uint prev_lane) {
    return {simd_shuffle(r.words.y, prev_lane), r.words, r.group};
  }

  METAL_FUNC uint2 decode_phase(uint phase) const {
    const uint a0 = prev, b0 = words.x;
    const uint a1 = words.x, b1 = words.y;
    uint st0, st1, fn0, fn1;
    if (phase == 0u) {
      st0 = (a0 << 8u) | (b0 >> 24u);
      st1 = (a1 << 8u) | (b1 >> 24u);
      fn0 = group.x & 0x07070707u;
      fn1 = group.z & 0x07070707u;
    } else if (phase == 1u) {
      st0 = (a0 << 16u) | (b0 >> 16u);
      st1 = (a1 << 16u) | (b1 >> 16u);
      fn0 = (group.x >> 3u) & 0x07070707u;
      fn1 = (group.z >> 3u) & 0x07070707u;
    } else if (phase == 2u) {
      st0 = (a0 << 24u) | (b0 >> 8u);
      st1 = (a1 << 24u) | (b1 >> 8u);
      fn0 = group.y & 0x07070707u;
      fn1 = fine_six(group.x, group.y);
    } else {
      st0 = b0;
      st1 = b1;
      fn0 = (group.y >> 3u) & 0x07070707u;
      fn1 = fine_seven(group.y, group.z);
    }
    return uint2(refine(st0, phase, 8u, 3u, fn0), refine(st1, phase, 8u, 3u, fn1));
  }
};

struct Pair {
  const device uint* tile;
  uint prev;
  uint2 words;
  uint3 group;

  // `prev_lane` holds the previous pair of the same tile.
  static METAL_FUNC Pair load(const device uint* tile, uint pair, uint prev_lane, uint fine_bits) {
    if (fine_bits != 3)
      return {tile, 0, 0, 0};
    const uint2 words = *reinterpret_cast<const device uint2*>(tile + 2 * pair);
    return {
        tile,
        simd_shuffle(words.y, prev_lane),
        words,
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
} // namespace uzu::trellis_tail_biting
