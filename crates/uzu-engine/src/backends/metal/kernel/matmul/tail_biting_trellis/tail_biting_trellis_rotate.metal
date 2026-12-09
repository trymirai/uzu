#include <metal_stdlib>
#include "../../common/defines.h"
#include "../../common/dsl.h"

using namespace metal;

// Tail-biting trellis rotations: `W x = s_out * H_out(W~ H_in(s_in * x))`,
// with `H` the orthonormal Sylvester Hadamard over contiguous blocks and `s`
// sign bits (bit `c % 32` of word `c / 32`; a set bit is -1).
//
// A thread holds 8 consecutive values of one block: strides 1..4 are in
// registers, strides 8..128 across simdgroup lanes, longer strides through
// threadgroup memory.

namespace {

constexpr constant uint VALUES = 8;

METAL_FUNC float sign_of(const device uint* signs, uint column) {
  return ((signs[column >> 5u] >> (column & 31u)) & 1u) != 0u ? -1.0f : 1.0f;
}

METAL_FUNC void butterflies_in_lanes(thread float (&values)[VALUES], uint lane, uint lane_strides) {
  for (uint stride = 1; stride < VALUES; stride <<= 1) {
    METAL_PRAGMA_UNROLL
    for (uint j = 0; j < VALUES; j++) {
      if ((j & stride) == 0) {
        const float low = values[j], high = values[j | stride];
        values[j] = low + high;
        values[j | stride] = low - high;
      }
    }
  }
  for (ushort stride = 1; stride < lane_strides; stride <<= 1) {
    METAL_PRAGMA_UNROLL
    for (uint j = 0; j < VALUES; j++) {
      const float other = simd_shuffle_xor(values[j], stride);
      values[j] = (lane & stride) != 0 ? other - values[j] : values[j] + other;
    }
  }
}

} // namespace

// `rotated[r] = H_BLOCK(s_in * input[r])`, and with `write_sums`, `sums[r][c]`,
// the f32 sum of `rotated[r]`'s bf16 values over columns `32 c .. 32 c + 31`,
// for the GEMV's centre term. With `expert_signs`, row `r` belongs to expert
// `expert_ids[r]` and takes that expert's row of `signs` (`[experts, columns / 32]`).
template <uint BLOCK>
VARIANTS(BLOCK, 128, 256, 512, 1024, 2048, 4096)
KERNEL(TailBitingTrellisRotateInput)(
    const device bfloat* input,
    const device uint* signs,
    const device uint* expert_ids OPTIONAL(expert_signs),
    device bfloat* rotated,
    device float* sums OPTIONAL(write_sums),
    const constant uint& rows,
    const constant uint& columns,
    const bool expert_signs SPECIALIZE,
    const bool write_sums SPECIALIZE,
    threadgroup float exchange[BLOCK],
    const uint row GROUPS(rows),
    const uint block GROUPS(columns / BLOCK),
    const uint thread_index THREADS(BLOCK / 8)
) {
  constexpr uint THREADS = BLOCK / VALUES;
  const uint lane = thread_index % 32u;
  const uint first = block * BLOCK + thread_index * VALUES;
  const device bfloat* source = input + (ulong)row * columns + first;
  const device uint* row_signs = expert_signs ? signs + (ulong)expert_ids[row] * (columns / 32u) : signs;
  float values[VALUES];
  METAL_PRAGMA_UNROLL
  for (uint j = 0; j < VALUES; j++) {
    values[j] = float(source[j]) * sign_of(row_signs, first + j);
  }
  butterflies_in_lanes(values, lane, min(THREADS, 32u));
  for (uint stride = 32; stride < THREADS; stride <<= 1) {
    METAL_PRAGMA_UNROLL
    for (uint j = 0; j < VALUES; j++) {
      exchange[thread_index * VALUES + j] = values[j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const bool high = (thread_index & stride) != 0;
    METAL_PRAGMA_UNROLL
    for (uint j = 0; j < VALUES; j++) {
      const float other = exchange[(thread_index ^ stride) * VALUES + j];
      values[j] = high ? other - values[j] : values[j] + other;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const float normalization = rsqrt(float(BLOCK));
  device bfloat* target = rotated + (ulong)row * columns + first;
  float sum = 0.0f;
  METAL_PRAGMA_UNROLL
  for (uint j = 0; j < VALUES; j++) {
    const bfloat value = bfloat(values[j] * normalization);
    target[j] = value;
    sum += float(value);
  }
  // Four threads hold one 32-column chunk.
  sum += simd_shuffle_xor(sum, ushort(1));
  sum += simd_shuffle_xor(sum, ushort(2));
  if (write_sums && thread_index % 4u == 0u) {
    sums[(ulong)row * (columns / 32u) + first / 32u] = sum;
  }
}

// `values[r][n] = s_out[n] * H_128(values[r])[n]` in place for `n < columns`,
// rows `row_stride` apart. Each 16-lane half simdgroup takes one 128-block.
// With `expert_signs`, `s_out` is expert `expert_ids[r]`'s row of `signs`.
KERNEL(TailBitingTrellisRotateOutput)(
    device bfloat* values,
    const device uint* signs,
    const device uint* expert_ids OPTIONAL(expert_signs),
    const constant uint& rows,
    const constant uint& columns,
    const constant uint& row_stride,
    const bool expert_signs SPECIALIZE,
    const uint row GROUPS(rows),
    const uint group GROUPS(columns.div_ceil(512)),
    const uint thread_index THREADS(64)
) {
  const uint block = group * 4u + thread_index / 16u;
  if (block * 128u >= columns) {
    return;
  }
  const uint first = block * 128u + (thread_index % 16u) * VALUES;
  device bfloat* target = values + (ulong)row * row_stride + first;
  float block_values[VALUES];
  METAL_PRAGMA_UNROLL
  for (uint j = 0; j < VALUES; j++) {
    block_values[j] = float(target[j]);
  }
  butterflies_in_lanes(block_values, thread_index % 32u, 16u);
  const device uint* row_signs = expert_signs ? signs + (ulong)expert_ids[row] * (columns / 32u) : signs;
  const float normalization = rsqrt(128.0f);
  METAL_PRAGMA_UNROLL
  for (uint j = 0; j < VALUES; j++) {
    target[j] = bfloat(block_values[j] * normalization * sign_of(row_signs, first + j));
  }
}
