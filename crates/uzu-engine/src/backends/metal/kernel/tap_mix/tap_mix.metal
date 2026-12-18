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
    constant uint& row_count,
    const uint row AXIS(row_count, 1),
    const uint channel AXIS(model_dim, 256)
) {
  const device T* row_taps = taps + size_t(row) * tap_count * model_dim + channel;
  float sum = 0.0f;
  for (uint tap = 0; tap < tap_count; ++tap) {
    sum += float(row_taps[tap * model_dim]) * tap_weights[tap * model_dim + channel];
  }
  output[size_t(row) * model_dim + channel] = sum;
}
