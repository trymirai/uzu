#include <metal_stdlib>
#include "../../common/defines.h"
#include "../../common/dsl.h"
#include "tail_biting_trellis_rotate.h"

using namespace metal;
using namespace uzu::tail_biting_trellis;

// `rotated[r] = H_BLOCK(s_in * input[r])`; with `write_sums`, 32-column sums for the GEMV centre term.
template <uint BLOCK>
VARIANTS(BLOCK, 128, 256, 512, 1024, 2048, 4096)
KERNEL(TailBitingTrellisRotateInput)(
    const device bfloat* input,
    const device uint* signs,
    device bfloat* rotated,
    device float* sums OPTIONAL(write_sums),
    const constant uint& rows,
    const constant uint& columns,
    const bool write_sums SPECIALIZE,
    threadgroup float exchange[BLOCK],
    const uint row GROUPS(rows),
    const uint block GROUPS(columns / BLOCK),
    const uint thread_index THREADS(BLOCK / 8)
) {
  const uint first = block * BLOCK + thread_index * ROTATE_VALUES;
  const device bfloat* source = input + (ulong)row * columns + first;
  float values[ROTATE_VALUES];
  METAL_PRAGMA_UNROLL
  for (uint j = 0; j < ROTATE_VALUES; j++) {
    values[j] = float(source[j]) * sign_of(signs, first + j);
  }
  butterflies_in_block<BLOCK>(values, thread_index, exchange);
  write_rotated<BLOCK>(
      values,
      rotated + (ulong)row * columns + first,
      sums + (ulong)row * (columns / 32u) + first / 32u,
      write_sums,
      thread_index
  );
}

// `values[r][n] = s_out[n] * H_128(values[r])[n]` in place.
KERNEL(TailBitingTrellisRotateOutput)(
    device bfloat* values,
    const device uint* signs,
    const constant uint& rows,
    const constant uint& columns,
    const constant uint& row_stride,
    const uint row GROUPS(rows),
    const uint group GROUPS(columns.div_ceil(512)),
    const uint thread_index THREADS(64)
) {
  const uint block = group * 4u + thread_index / 16u;
  if (block * 128u >= columns) {
    return;
  }
  const uint first = block * 128u + (thread_index % 16u) * ROTATE_VALUES;
  device bfloat* target = values + (ulong)row * row_stride + first;
  float block_values[ROTATE_VALUES];
  METAL_PRAGMA_UNROLL
  for (uint j = 0; j < ROTATE_VALUES; j++) {
    block_values[j] = float(target[j]);
  }
  butterflies_in_lanes(block_values, thread_index % 32u, 16u);
  const float normalization = rsqrt(128.0f);
  METAL_PRAGMA_UNROLL
  for (uint j = 0; j < ROTATE_VALUES; j++) {
    target[j] = bfloat(block_values[j] * normalization * sign_of(signs, first + j));
  }
}
