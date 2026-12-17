#include "../../common/dsl.h"
#include "tail_biting_trellis_rotate.h"

using namespace metal;
using namespace uzu::tail_biting_trellis;

// `rotated[r] = H_128(s_in * input[r])`; with `write_sums`, 32-column sums for the GEMV centre term.
KERNEL(TailBitingTrellisRotateInput)(
    const device bfloat* input,
    const device uint* signs,
    device bfloat* rotated,
    device float* sums OPTIONAL(write_sums),
    const constant uint& rows,
    const constant uint& columns,
    const bool write_sums SPECIALIZE,
    const uint row GROUPS(rows),
    const uint group GROUPS(columns.div_ceil(512)),
    const uint thread_index THREADS(64)
) {
  const uint first = group * 512u + thread_index * ROTATE_VALUES;
  if (first >= columns) {
    return;
  }
  const device bfloat* source = input + size_t(row) * columns + first;
  alignas(16) float values[ROTATE_VALUES];
  METAL_PRAGMA_UNROLL
  for (uint j = 0; j < ROTATE_VALUES; j++) {
    values[j] = float(source[j]) * sign_of(signs, first + j);
  }
  hadamard::simdgroup_transform<ROTATE_VALUES, ROTATE_LANES, ROTATE_LANES - 1, false>(
      ushort(thread_index % METAL_SIMD_SIZE),
      values
  );
  write_rotated(
      values,
      rotated + size_t(row) * columns + first,
      write_sums ? sums + size_t(row) * (columns / 32u) + first / 32u : nullptr,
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
  const uint first = group * 512u + thread_index * ROTATE_VALUES;
  if (first >= columns) {
    return;
  }
  device bfloat* target = values + size_t(row) * row_stride + first;
  alignas(16) float block_values[ROTATE_VALUES];
  METAL_PRAGMA_UNROLL
  for (uint j = 0; j < ROTATE_VALUES; j++) {
    block_values[j] = float(target[j]);
  }
  hadamard::simdgroup_transform<ROTATE_VALUES, ROTATE_LANES, ROTATE_LANES - 1, false>(
      ushort(thread_index % METAL_SIMD_SIZE),
      block_values
  );
  const float normalization = rsqrt(128.0f);
  METAL_PRAGMA_UNROLL
  for (uint j = 0; j < ROTATE_VALUES; j++) {
    target[j] = bfloat(block_values[j] * normalization * sign_of(signs, first + j));
  }
}
