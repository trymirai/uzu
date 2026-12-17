#pragma once
// `W x = s_out * H_out(W~ H_in(s_in * x))`. A thread holds 8 consecutive values of a 128-value block across 16 lanes.

#include "../../hadamard_transform/hadamard_transform.h"

namespace uzu {
namespace tail_biting_trellis {

UZU_CONST ushort ROTATE_VALUES = 8;
UZU_CONST ushort ROTATE_LANES = 16;

METAL_FUNC float sign_of(const device uint* signs, uint column) {
  return ((signs[column >> 5u] >> (column & 31u)) & 1u) != 0u ? -1.0f : 1.0f;
}

// Writes `bf16(values / sqrt(128))`, and with `write_sums` each 32 columns' f32 sum of those bf16 values.
METAL_FUNC void write_rotated(
    const thread float (&values)[ROTATE_VALUES],
    device bfloat* target,
    device float* sums,
    bool write_sums,
    uint thread_index
) {
  const float normalization = rsqrt(128.0f);
  float sum = 0.0f;
  METAL_PRAGMA_UNROLL
  for (uint j = 0; j < ROTATE_VALUES; j++) {
    const bfloat value = bfloat(values[j] * normalization);
    target[j] = value;
    if (write_sums) {
      sum += float(value);
    }
  }
  if (write_sums) {
    sum += simd_shuffle_xor(sum, ushort(1));
    sum += simd_shuffle_xor(sum, ushort(2));
    if (thread_index % 4u == 0u) {
      *sums = sum;
    }
  }
}

} // namespace tail_biting_trellis
} // namespace uzu
