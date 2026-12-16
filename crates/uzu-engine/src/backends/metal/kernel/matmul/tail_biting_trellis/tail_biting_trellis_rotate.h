#pragma once
// `W x = s_out * H_out(W~ H_in(s_in * x))`. A thread holds 8 consecutive values of a block: strides up to 4 in
// registers, up to 128 across lanes, longer through threadgroup memory. The butterflies are unnormalized.

#include <metal_stdlib>
#include "../../common/defines.h"

namespace uzu {
namespace tail_biting_trellis {

UZU_CONST uint ROTATE_VALUES = 8;

METAL_FUNC float sign_of(const device uint* signs, uint column) {
  return ((signs[column >> 5u] >> (column & 31u)) & 1u) != 0u ? -1.0f : 1.0f;
}

METAL_FUNC void butterflies_in_lanes(thread float (&values)[ROTATE_VALUES], uint lane, uint lane_strides) {
  for (uint stride = 1; stride < ROTATE_VALUES; stride <<= 1) {
    METAL_PRAGMA_UNROLL
    for (uint j = 0; j < ROTATE_VALUES; j++) {
      if ((j & stride) == 0) {
        const float low = values[j], high = values[j | stride];
        values[j] = low + high;
        values[j | stride] = low - high;
      }
    }
  }
  for (ushort stride = 1; stride < lane_strides; stride <<= 1) {
    METAL_PRAGMA_UNROLL
    for (uint j = 0; j < ROTATE_VALUES; j++) {
      const float other = simd_shuffle_xor(values[j], stride);
      values[j] = (lane & stride) != 0 ? other - values[j] : values[j] + other;
    }
  }
}

template <uint BLOCK>
METAL_FUNC void butterflies_in_block(
    thread float (&values)[ROTATE_VALUES],
    uint thread_index,
    threadgroup float* exchange
) {
  constexpr uint THREADS = BLOCK / ROTATE_VALUES;
  butterflies_in_lanes(values, thread_index % 32u, min(THREADS, 32u));
  for (uint stride = 32; stride < THREADS; stride <<= 1) {
    METAL_PRAGMA_UNROLL
    for (uint j = 0; j < ROTATE_VALUES; j++) {
      exchange[thread_index * ROTATE_VALUES + j] = values[j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const bool high = (thread_index & stride) != 0;
    METAL_PRAGMA_UNROLL
    for (uint j = 0; j < ROTATE_VALUES; j++) {
      const float other = exchange[(thread_index ^ stride) * ROTATE_VALUES + j];
      values[j] = high ? other - values[j] : values[j] + other;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// Writes `bf16(values / sqrt(BLOCK))`, and with `write_sums` each 32 columns' f32 sum of those bf16 values.
template <uint BLOCK>
METAL_FUNC void write_rotated(
    thread float (&values)[ROTATE_VALUES],
    device bfloat* target,
    device float* sums,
    bool write_sums,
    uint thread_index
) {
  const float normalization = rsqrt(float(BLOCK));
  float sum = 0.0f;
  METAL_PRAGMA_UNROLL
  for (uint j = 0; j < ROTATE_VALUES; j++) {
    const bfloat value = bfloat(values[j] * normalization);
    target[j] = value;
    sum += float(value);
  }
  sum += simd_shuffle_xor(sum, ushort(1));
  sum += simd_shuffle_xor(sum, ushort(2));
  if (write_sums && thread_index % 4u == 0u) {
    *sums = sum;
  }
}

} // namespace tail_biting_trellis
} // namespace uzu
