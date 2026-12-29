#pragma once

#include <metal_stdlib>
#include "../common/defines.h"
#include "../generated/attention.h"
#include "int8_quantization.h"
#include "kv_layout.h"

namespace uzu::kv_layout {

// A row's largest INT8 code is 127 and becomes 7, so INT4 rows keep the INT8 scale and this constant.
UZU_CONST float INT4_MAX = 7.0f;
UZU_CONST float INT4_SCALE = INT8_MAX / INT4_MAX;

// Flips the sign bits, so that a nibble holds its code plus 8.
UZU_CONST uint INT4_SIGN_BITS = 0x88888888u;

// 16 codes at an offset counted in codes, four in the low half of each word, for `unpack_int4_to_f16`.
METAL_FUNC uint4 load_int4_vector(const device uchar* codes, size_t offset) {
  const uint2 packed = *reinterpret_cast<const device uint2*>(codes + offset / 2) ^ INT4_SIGN_BITS;
  return uint4(as_type<ushort4>(packed));
}

// 4 codes at an offset counted in codes, for `unpack_int4_to_f16`.
METAL_FUNC uint load_int4_word(const device uchar* codes, size_t offset) {
  return uint(*reinterpret_cast<const device ushort*>(codes + offset / 2)) ^ (INT4_SIGN_BITS & 0xFFFFu);
}

// Low nibble first. A nibble in the mantissa of 1024.0h adds its value, so this costs about as much as INT8 codes do.
METAL_FUNC half4 unpack_int4_to_f16(uint word) {
  const uint spread = word | (word << 8);
  const half2 even = as_type<half2>((spread & 0x000F000Fu) | 0x64006400u);
  const half2 odd = as_type<half2>(((spread >> 4) & 0x000F000Fu) | 0x64006400u);
  return half4(even.x, odd.x, even.y, odd.y) - 1032.0h;
}

// Widens 16 `RowMajor` codes, low nibble first, to INT8 ones that are 16 times as large.
METAL_FUNC uint4 widen_int4_vector(uint2 packed) {
  const uint4 nibbles = uint4(as_type<ushort4>(packed));
  const uint4 pairs = (nibbles | nibbles << 8) & 0x00FF00FFu;
  return (pairs << 4 | pairs << 8) & 0xF0F0F0F0u;
}

// INT4 codes of an `MxuTiled` cache. Every byte pairs a code (low nibble) with the one 4 codes later, so that 8 bytes
// widen to 16 INT8 operands without moving codes between bytes. A widened code is 16 times the INT4 one; values keep
// their bias, 128 after widening.
UZU_CONST float WIDENED_INT4_SCALE = INT4_SCALE / 16.0f;

// 16 codes at an offset counted in codes, which must be a multiple of 16.
METAL_FUNC uint4 load_widened_int4(const device uchar* codes, uint offset) {
  const uint2 packed = *reinterpret_cast<const device uint2*>(codes + offset / 2);
  return uint4(packed.x << 4, packed.x, packed.y << 4, packed.y) & 0xF0F0F0F0u;
}

// 4 codes at an offset counted in codes, which must be a multiple of 4.
METAL_FUNC uint load_widened_int4_word(const device uchar* codes, uint offset) {
  const uint packed = *reinterpret_cast<const device uint*>(codes + offset / 8 * 4);
  return (offset & 4u ? packed : packed << 4) & 0xF0F0F0F0u;
}

// Codes of rows that are INT8 or, in demoted tiles, INT4. Only sparse kernels read both in one pass: every query picks
// its own keys, so there is no list of tiles to split by format.
struct DemotedRows {
  // Tags the offset of an INT4 row. Offsets of rows are multiples of 4.
  UZU_CONST uint OFFSET_TAG = 1u;
  // Tags the index of an INT4 row. Unlike a tagged row, `NO_KEY_SLOT` is negative.
  UZU_CONST int ROW_TAG = 1 << 30;

  const device uchar* key_codes;
  const device uchar* value_codes;
  // A bit per tile. Tiles past `tile_count` are INT8.
  const device uint* tile_bits;
  uint tile_count;
  bool enabled;

  METAL_FUNC static DemotedRows make(
      const device uchar* key_codes,
      const device uchar* value_codes,
      const device uint* tile_bits,
      const constant uzu::attention::KeyTiles& tiles,
      bool enabled
  ) {
    return {key_codes, value_codes, tile_bits, enabled ? tiles.listed_count : 0u, enabled};
  }

  METAL_FUNC bool contains(uint key) const thread {
    const uint tile = key / TILE_KEYS;
    return enabled && tile < tile_count && (tile_bits[tile / 32u] >> (tile % 32u) & 1u) != 0u;
  }

  METAL_FUNC bool is_tagged(int row) const thread { return enabled && row >= ROW_TAG; }

  // Like `load_code_words`, for offsets that `OFFSET_TAG` marks. INT4 codes come widened.
  METAL_FUNC uint4
  load_words(const device uchar* int8_codes, const device uchar* int4_codes, uint4 offsets, bool gather) const thread {
    if (!gather) {
      const uint offset = offsets.x & ~OFFSET_TAG;
      return offsets.x & OFFSET_TAG ? load_widened_int4(int4_codes, offset)
                                    : *reinterpret_cast<const device uint4*>(int8_codes + offset);
    }
    uint4 words;
    METAL_PRAGMA_UNROLL
    for (uint word = 0; word < 4; ++word) {
      const uint offset = offsets[word] & ~OFFSET_TAG;
      words[word] = offsets[word] & OFFSET_TAG ? load_widened_int4_word(int4_codes, offset)
                                               : *reinterpret_cast<const device uint*>(int8_codes + offset);
    }
    return words;
  }
};

} // namespace uzu::kv_layout
