#pragma once

#include <metal_stdlib>
#include "../common/defines.h"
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

} // namespace uzu::kv_layout
