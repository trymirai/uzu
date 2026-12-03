#include <metal_stdlib>
#include "../common/dsl.h"

template <typename T>
VARIANTS(T, bfloat)
PUBLIC KERNEL(TapMix)(
    const device T* taps,
    const device float* tap_weights,
    device float* output,
    constant uint& tap_count,
    constant uint& model_dim,
    constant uint& vector_count,
    const uint position AXIS(vector_count, 256)
) {
  const uint vectors_per_row = model_dim / 4;
  const uint row = position / vectors_per_row;
  const uint channel = (position % vectors_per_row) * 4;
  const device T* row_taps = taps + size_t(row) * tap_count * model_dim + channel;
  float4 sum = 0.0f;
  for (uint tap = 0; tap < tap_count; ++tap) {
    const float4 tap_values = float4(*reinterpret_cast<const device vec<T, 4>*>(row_taps + tap * model_dim));
    sum += tap_values * *reinterpret_cast<const device float4*>(tap_weights + tap * model_dim + channel);
  }
  *reinterpret_cast<device float4*>(output + size_t(position) * 4) = sum;
}
