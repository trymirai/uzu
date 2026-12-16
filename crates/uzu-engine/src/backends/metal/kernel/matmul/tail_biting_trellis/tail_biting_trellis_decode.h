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

// Step `t`'s state: the `L` circular stream bits ending just before bit `(t + 1) * COARSE_BITS`.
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

template <typename C>
METAL_FUNC uint step_fine(const device uint* tile, uint t) {
  const device uint* fine = tile + C::COARSE_WORDS;
  if constexpr (C::FINE_BITS == 2) {
    return (fine[t >> 2u] >> (2u * (t & 3u))) & 0x03030303u;
  } else if constexpr (C::FINE_BITS == 4) {
    return (fine[t >> 1u] >> (4u * (t & 1u))) & 0x0F0F0F0Fu;
  } else {
    const device uint* group = fine + 3u * (t >> 3u);
    const uint lane = t & 7u;
    if (lane < 6u) {
      return (group[lane >> 1u] >> (3u * (lane & 1u))) & 0x07070707u;
    }
    if (lane == 6u) {
      return ((group[0] >> 6u) & 0x03030303u) | ((group[1] >> 4u) & 0x04040404u);
    }
    return ((group[1] >> 7u) & 0x01010101u) | ((group[2] >> 5u) & 0x06060606u);
  }
}

template <typename C>
METAL_FUNC uint step_word(const device uint* tile, uint t) {
  const uint state = step_state<C>(tile, t);
  if constexpr (C::FINE_BITS == 0) {
    return hash_word(state, t & 3u);
  } else {
    return split_word<C>(state, t & 3u, step_fine<C>(tile, t));
  }
}

// Tile row `rr`'s 16 values (steps `4 rr .. 4 rr + 3`) from one MSB-aligned run of the coarse stream; the offsets
// depend on `rr` only, so `make` runs once and `load` once per tile. Only `rr = 0` wraps around the stream.
template <uint CODE>
struct TileRow {
  using C = Code<CODE>;
  UZU_CONST uint SPAN_BITS = 3u * C::COARSE_BITS + C::L;
  UZU_CONST uint RUN_WORDS = (SPAN_BITS + 31u) / 32u;
  UZU_CONST uint RAW_WORDS = RUN_WORDS + 1u;
  UZU_CONST uint FINE_WORDS = C::FINE_BITS == 0 ? 0 : C::FINE_BITS == 2 ? 1 : C::FINE_BITS == 3 ? 3 : 2;

  struct Run {
    uint words[RUN_WORDS];
    uint fine[FINE_WORDS == 0 ? 1 : FINE_WORDS];
  };

  ushort raw_offset[RAW_WORDS];
  ushort fine_offset;
  uint shift;
  bool odd_row;

  static METAL_FUNC TileRow make(uint rr) {
    TileRow row;
    // `p0` lifted by one whole stream, so `rr = 0` wraps to the last word.
    const uint p0 = (4u * rr + 1u) * C::COARSE_BITS + 64u * C::COARSE_BITS - C::L;
    METAL_PRAGMA_UNROLL
    for (uint i = 0; i < RAW_WORDS; i++) {
      row.raw_offset[i] = ushort(((p0 >> 5u) + i) % C::COARSE_WORDS);
    }
    row.shift = p0 & 31u;
    row.odd_row = (rr & 1u) != 0u;
    row.fine_offset = ushort(
        C::COARSE_WORDS + (C::FINE_BITS == 2   ? rr
                           : C::FINE_BITS == 3 ? 3u * (rr >> 1u)
                                               : 2u * rr)
    );
    return row;
  }

  METAL_FUNC Run load(const device uint* tile) const thread {
    Run run;
    uint raw[RAW_WORDS];
    METAL_PRAGMA_UNROLL
    for (uint i = 0; i < RAW_WORDS; i++) {
      raw[i] = tile[raw_offset[i]];
    }
    METAL_PRAGMA_UNROLL
    for (uint i = 0; i < FINE_WORDS; i++) {
      run.fine[i] = tile[fine_offset + i];
    }
    METAL_PRAGMA_UNROLL
    for (uint i = 0; i < RUN_WORDS; i++) {
      run.words[i] = uint((((ulong)raw[i] << 32) | (ulong)raw[i + 1]) >> (32u - shift));
    }
    return run;
  }

  template <uint S>
  METAL_FUNC uint word(const thread Run& run) const thread {
    constexpr uint BIT = S * C::COARSE_BITS;
    constexpr uint WORD = BIT >> 5u;
    constexpr uint OFFSET = BIT & 31u;
    static_assert(OFFSET == 0u || WORD + 1u < RUN_WORDS, "run is too short for its last window");
    uint window = run.words[WORD];
    if constexpr (OFFSET != 0u) {
      window = (window << OFFSET) | (run.words[WORD + 1u] >> (32u - OFFSET));
    }
    const uint state = window >> (32u - C::L);
    if constexpr (C::FINE_BITS == 0) {
      return hash_word(state, S);
    } else {
      return split_word<C>(state, S, fine_bits<S>(run));
    }
  }

private:
  template <uint S>
  METAL_FUNC uint fine_bits(const thread Run& run) const thread {
    if constexpr (C::FINE_BITS == 2) {
      return (run.fine[0] >> (2u * S)) & 0x03030303u;
    } else if constexpr (C::FINE_BITS == 4) {
      return (run.fine[S >> 1u] >> (4u * (S & 1u))) & 0x0F0F0F0Fu;
    } else {
      // `f = 3`: an even tile row holds group steps 0..3, an odd one 4..7.
      const uint u0 = run.fine[0], u1 = run.fine[1], u2 = run.fine[2];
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
      return odd_row ? odd : even;
    }
  }
};

} // namespace tail_biting_trellis
} // namespace uzu
