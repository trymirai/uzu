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

  METAL_FUNC uint2 states(uint phase) const {
    if (phase == 3u)
      return words;
    return (uint2(prev, words.x) << (8u * phase + 8u)) | (words >> (24u - 8u * phase));
  }

  METAL_FUNC uint2 decode_phase(uint phase) const {
    const uint2 st = states(phase);
    return uint2(coarse_hash(st.x, phase), coarse_hash(st.y, phase));
  }
};

// Fast 4-word register window for coarse_bits == 10, fine_bits == 0 (2.5 bpw, 20 uints = 80B/tile).
// A pair is 80 bits. Odd pairs start mid-word and are realigned, so both parities share one decode path.
struct Coarse10Pair {
  static constant constexpr uint WORDS = 20u;
  uint4 w;

  template <typename LoadU1, typename LoadU2>
  static METAL_FUNC uint3 load_raw(const device uint* tile, uint pair, LoadU1 load_u1, LoadU2) {
    const uint base = (5u * pair) >> 1u;
    return uint3(load_u1(tile + base), load_u1(tile + base + 1u), load_u1(tile + base + 2u));
  }

  static METAL_FUNC Coarse10Pair from_raw(uint3 r, uint pair, uint prev_lane) {
    const uint last = (r.y << 16u) | (r.z >> 16u);
    const uint3 own = (pair & 1u) != 0u ? uint3((r.x << 16u) | (r.y >> 16u), last, r.z << 16u) : r;
    return {uint4(simd_shuffle((pair & 1u) != 0u ? r.z : last, prev_lane), own)};
  }

  METAL_FUNC uint2 decode_phase(uint phase) const {
    // off0 = 10: rel = {10, 20, 30, 40, 50, 60, 70, 80}
    uint st0, st1;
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

// Fast non-overlapping register window for coarse_bits == 6, fine_bits == 2 (3.5 bpw, 28 uints = 112B/tile).
// Even pairs load 2 coarse uints, odd pairs load 1 coarse uint (12 total), plus 2 fine uints each (16 total).
struct Fine2C6Pair {
  static constant constexpr uint WORDS = 28u;
  uint3 c;
  uint2 f;
  bool odd;

  struct Raw {
    uint2 coarse;
    uint2 fine;
  };

  template <typename LoadU1, typename LoadU2>
  static METAL_FUNC Raw load_raw(const device uint* tile, uint pair, LoadU1 load_u1, LoadU2) {
    const bool odd = (pair & 1u) != 0u;
    const uint cbase = (pair >> 1u) * 3u + (odd ? 2u : 0u);
    const uint ca = load_u1(tile + cbase);
    const uint cb = odd ? 0u : load_u1(tile + cbase + 1u);
    const uint fbase = 12u + 2u * pair;
    const uint2 fine(load_u1(tile + fbase), load_u1(tile + fbase + 1u));
    return {uint2(ca, cb), fine};
  }

  static METAL_FUNC Fine2C6Pair from_raw(Raw r, uint pair, uint prev_lane) {
    const bool odd = (pair & 1u) != 0u;
    const uint prev_a = simd_shuffle(r.coarse.x, prev_lane);
    const uint prev_b = simd_shuffle(r.coarse.y, prev_lane);
    const uint3 c = odd ? uint3(prev_a, prev_b, r.coarse.x) : uint3(prev_a, r.coarse.x, r.coarse.y);
    return {c, r.fine, odd};
  }

  METAL_FUNC uint2 decode_phase(uint phase) const {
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
    const uint sh = 2u * phase;
    const uint fn0 = (f.x >> sh) & 0x03030303u;
    const uint fn1 = (f.y >> sh) & 0x03030303u;
    return uint2(refine(st0, phase, 6u, 2u, fn0), refine(st1, phase, 6u, 2u, fn1));
  }
};

// Fast non-overlapping register window for coarse_bits == 8, fine_bits == 2 (4.0 bpw, 32 uints = 128B/tile).
// Each of the 8 pair lanes loads 2 coarse uints + 2 fine uints and shuffles prev from (pair-1)&7.
struct Fine2C8Pair {
  static constant constexpr uint WORDS = 32u;
  Coarse8Pair coarse;
  uint2 fine;

  struct Raw {
    uint2 words;
    uint2 fine;
  };

  template <typename LoadU1, typename LoadU2>
  static METAL_FUNC Raw load_raw(const device uint* tile, uint pair, LoadU1, LoadU2 load_u2) {
    return {load_u2(tile + 2u * pair), load_u2(tile + 16u + 2u * pair)};
  }

  static METAL_FUNC Fine2C8Pair from_raw(Raw r, uint pair, uint prev_lane) {
    return {Coarse8Pair::from_raw(r.words, pair, prev_lane), r.fine};
  }

  METAL_FUNC uint2 decode_phase(uint phase) const {
    const uint2 st = coarse.states(phase);
    const uint2 fn = (fine >> (2u * phase)) & 0x03030303u;
    return uint2(refine(st.x, phase, 8u, 2u, fn.x), refine(st.y, phase, 8u, 2u, fn.y));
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
    const uint2 st = Coarse8Pair{prev, words}.states(phase);
    uint2 fn;
    if (phase == 0u) {
      fn = group.xz & 0x07070707u;
    } else if (phase == 1u) {
      fn = (group.xz >> 3u) & 0x07070707u;
    } else if (phase == 2u) {
      fn = uint2(group.y & 0x07070707u, fine_six(group.x, group.y));
    } else {
      fn = uint2((group.y >> 3u) & 0x07070707u, fine_seven(group.y, group.z));
    }
    return uint2(refine(st.x, phase, 8u, 3u, fn.x), refine(st.y, phase, 8u, 3u, fn.y));
  }
};

// SIMD lanes of a 16-row slab, in cooperative-matrix order: eight row pairs by four K tiles.
struct PairLane {
  uint pair, tile, previous;

  static METAL_FUNC PairLane from(uint lane) {
    const uint pair = ((lane >> 2) & 4) | ((lane >> 1) & 3);
    const uint previous = (pair + 7) & 7;
    return {pair, ((lane >> 2) & 2) | (lane & 1), ((previous & 4) << 2) | (lane & 9) | ((previous & 3) << 1)};
  }
};

// Two rows of one tile, held in registers for every rate with a dedicated window.
struct Pair {
  const device uint* tile;
  uint4 words;
  uint3 group;

  static METAL_FUNC Pair load(const device uint* tile, PairLane lane, uint coarse_bits, uint fine_bits) {
    const auto u1 = [](const device uint* p) { return *p; };
    const auto u2 = [](const device uint* p) { return *reinterpret_cast<const device uint2*>(p); };
    const uint pair = lane.pair, previous = lane.previous;
    if (fine_bits == 0 && coarse_bits == 8) {
      const auto window = Coarse8Pair::from_raw(Coarse8Pair::load_raw(tile, pair, u1, u2), pair, previous);
      return {tile, uint4(window.prev, window.words, 0), 0};
    }
    if (fine_bits == 0 && coarse_bits == 10)
      return {tile, Coarse10Pair::from_raw(Coarse10Pair::load_raw(tile, pair, u1, u2), pair, previous).w, 0};
    if (fine_bits == 0 && coarse_bits == 12)
      return {tile, Coarse12Pair::from_raw(Coarse12Pair::load_raw(tile, pair, u1, u2), pair, previous).w, 0};
    if (fine_bits == 2 && coarse_bits == 8) {
      const auto window = Fine2C8Pair::from_raw(Fine2C8Pair::load_raw(tile, pair, u1, u2), pair, previous);
      return {tile, uint4(window.coarse.prev, window.coarse.words, 0), uint3(window.fine, 0)};
    }
    if (fine_bits == 3) {
      const auto window = Fine3Pair::from_raw(Fine3Pair::load_raw(tile, pair, u1, u2), pair, previous);
      return {tile, uint4(window.prev, window.words, 0), window.group};
    }
    return {tile, 0, 0};
  }

  METAL_FUNC uint2 decode_phase(uint pair, uint phase, uint coarse_bits, uint fine_bits) const {
    if (fine_bits == 0 && coarse_bits == 8)
      return Coarse8Pair{words.x, words.yz}.decode_phase(phase);
    if (fine_bits == 0 && coarse_bits == 10)
      return Coarse10Pair{words}.decode_phase(phase);
    if (fine_bits == 0 && coarse_bits == 12)
      return Coarse12Pair{words}.decode_phase(phase);
    if (fine_bits == 2 && coarse_bits == 8)
      return Fine2C8Pair{{words.x, words.yz}, group.xy}.decode_phase(phase);
    if (fine_bits == 3)
      return Fine3Pair{words.x, words.yz, group}.decode_phase(phase);
    return uint2(
        levels(tile, 8 * pair + phase, coarse_bits, fine_bits),
        levels(tile, 8 * pair + 4 + phase, coarse_bits, fine_bits)
    );
  }
};
} // namespace uzu::trellis_tail_biting
