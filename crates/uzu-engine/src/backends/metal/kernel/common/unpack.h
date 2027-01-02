#pragma once

#include <metal_stdlib>
#include <metal_packed_numeric>
#include "defines.h"

// At 1024 each mantissa increment is one. Trellis projections can remove
// this bias once per output using the sum of the input row.
static inline half4 biased_bytes(uint word) {
  const uint2 pairs = uint2(word, word >> 8) & 0x00ff00ffu;
  return as_type<half4>(pairs | 0x64006400u).xzyw;
}

static inline half4 unpack_word_u8_to_f16_soft(uint word) { return biased_bytes(word) - 1024.0h; }

static inline half4 unpack_word_u8_to_f16(uint word) {
  if (__metal_supports_family(MTL_GPU_FAMILY_APPLE11)) {
    return metal::unpack<half>(metal::packed_uint8b<4>(as_type<packed_uchar4>(word)));
  } else {
    return unpack_word_u8_to_f16_soft(word);
  }
}

static inline half4 unpack_word_i8_to_f16_soft(uint word) {
  return unpack_word_u8_to_f16_soft(word ^ 0x80808080u) - 128.0h;
}

static inline half4 unpack_word_i8_to_f16(uint word) {
  if (__metal_supports_family(MTL_GPU_FAMILY_APPLE11)) {
    return metal::unpack<half>(metal::packed_int8b<4>(as_type<packed_char4>(word)));
  } else {
    return unpack_word_i8_to_f16_soft(word);
  }
}
