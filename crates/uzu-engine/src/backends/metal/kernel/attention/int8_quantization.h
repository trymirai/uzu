#pragma once

#include <metal_stdlib>
#include "../common/defines.h"

UZU_CONST float INT8_MAX = 127.0f;

template <ushort VALUES_PER_LANE>
METAL_FUNC bfloat kv_quantize_row(const thread float* values, thread int* codes) {
  float abs_max = 0.0f;
  METAL_PRAGMA_UNROLL
  for (ushort value_index = 0; value_index < VALUES_PER_LANE; ++value_index) {
    abs_max = metal::max(abs_max, metal::abs(values[value_index]));
  }
  abs_max = metal::simd_max(abs_max);
  // Exact for divisors of at most 8 significant bits: 127 and bf16 scales.
  const auto divide = [](float dividend, float divisor) {
    const float reciprocal = 1.0f / divisor;
    const float correction = metal::fma(-reciprocal, divisor, 1.0f) * reciprocal;
    return metal::fma(dividend, reciprocal, dividend * correction);
  };
  const bfloat scale = bfloat(abs_max > 0.0f ? divide(abs_max, INT8_MAX) : 1.0f);
  METAL_PRAGMA_UNROLL
  for (ushort value_index = 0; value_index < VALUES_PER_LANE; ++value_index) {
    codes[value_index] = int(metal::clamp(metal::rint(divide(values[value_index], float(scale))), -INT8_MAX, INT8_MAX));
  }
  return scale;
}
