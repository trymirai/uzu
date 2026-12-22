#pragma once

#include <metal_stdlib>
#include <metal_packed_numeric>
#include "defines.h"

static inline half4 unpack_word_u8_to_f16_soft(uint word) {
  const half2 even = as_type<half2>((word & 0x00ff00ffu) | 0x64006400u);
  const half2 odd = as_type<half2>(((word >> 8) & 0x00ff00ffu) | 0x64006400u);
  return half4(even.x, odd.x, even.y, odd.y) - 1024.0h;
}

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
