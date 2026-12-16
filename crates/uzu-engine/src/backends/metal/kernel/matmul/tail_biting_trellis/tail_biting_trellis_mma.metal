#include "../../common/dsl.h"
#include "tail_biting_trellis_mma.h"
#include "tail_biting_trellis_rotate.h"

using namespace metal;
using namespace uzu;

// Up to 16 activation rows: one 16-row output tile per threadgroup, each simdgroup a quarter of K.
template <uint CODE>
VARIANTS(CODE, 0, 1, 2, 3, 4, 5, 6, 7, 8)
KERNEL(TailBitingTrellisMma)(
    const device uint* codes,
    const device half* scales,
    const device bfloat* a,
    const device float* activation_sums,
    device bfloat* d,
    const constant uint& in_vec_size,
    const constant uint& out_vec_size,
    const constant uint& output_row_stride,
    const constant uint& batch_size,
    const constant float& code_scale,
    threadgroup float partial_sums[3 * 32 * 8],
    const uint output_tile_idx GROUPS(out_vec_size / 16),
    const uint lane THREADS(32),
    const uint simd_group THREADS(4)
) {
  const uint row0 = 16u * output_tile_idx;
  const uint quarter = in_vec_size / 64u;
  const auto row_of = [&](uint r) { return min(r, batch_size - 1u); };
  F32x8 sums[1] = {};
  tail_biting_trellis::mma_tiles<CODE, 1>(
      codes,
      a,
      row_of,
      in_vec_size,
      row0,
      simd_group * quarter,
      (simd_group + 1u) * quarter,
      lane,
      sums
  );
  threadgroup float* own = partial_sums + 8u * lane;
  if (simd_group != 0u) {
    for (uint e = 0; e < 8u; e++) {
      own[256u * (simd_group - 1u) + e] = sums[0][e];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (simd_group != 0u) {
    return;
  }
  for (uint s = 0; s < 3u; s++) {
    for (uint e = 0; e < 8u; e++) {
      sums[0][e] += own[256u * s + e];
    }
  }
  tail_biting_trellis::mma_store<CODE, 1>(
      sums,
      scales,
      code_scale,
      activation_sums,
      row_of,
      [&](uint row, uint column, BF16x4 values) {
        *reinterpret_cast<device BF16x4*>(d + (ulong)row * output_row_stride + column) = values;
      },
      in_vec_size,
      batch_size,
      row0,
      lane
  );
}

// Any number of activation rows, 32 at a time: `d[r] = s_out * H_128(W~ a[r])`. A threadgroup owns whole 128-row
// output blocks, so it rotates them itself; rounding to bf16 first gives the same bits as rotating in place.
template <uint CODE>
VARIANTS(CODE, 0, 1, 2, 3, 4, 5, 6, 7, 8)
KERNEL(TailBitingTrellisMmaBatch)(
    const device uint* codes,
    const device half* scales,
    const device bfloat* a,
    const device float* activation_sums,
    const device uint* output_signs,
    device bfloat* d,
    const constant uint& in_vec_size,
    const constant uint& out_vec_size,
    const constant uint& output_row_stride,
    const constant uint& batch_size,
    const constant float& code_scale,
    threadgroup bfloat product[32 * 128],
    const uint row_chunk GROUPS(batch_size.div_ceil(32)),
    const uint output_block GROUPS(out_vec_size / 128),
    const uint lane THREADS(32),
    const uint simd_group THREADS(8)
) {
  const uint first_row = 32u * row_chunk;
  const uint rows = min(batch_size - first_row, 32u);
  const uint block0 = 128u * output_block;
  const auto row_of = [&](uint r) { return first_row + min(r, rows - 1u); };
  F32x8 sums[2] = {};
  tail_biting_trellis::mma_tiles<CODE, 2>(
      codes,
      a,
      row_of,
      in_vec_size,
      block0 + 16u * simd_group,
      0u,
      in_vec_size / 16u,
      lane,
      sums
  );
  tail_biting_trellis::mma_store<CODE, 2>(
      sums,
      scales,
      code_scale,
      activation_sums,
      row_of,
      [&](uint row, uint column, BF16x4 values) {
        *reinterpret_cast<threadgroup BF16x4*>(product + 128u * row + column - block0) = values;
      },
      in_vec_size,
      rows,
      block0 + 16u * simd_group,
      lane
  );
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // Each 16-lane half simdgroup rotates one row's block; rows past `rows` rotate stale values and store nothing.
  const uint first = (lane % 16u) * tail_biting_trellis::ROTATE_VALUES;
  for (uint row = 2u * simd_group + lane / 16u; row < 32u; row += 16u) {
    float values[tail_biting_trellis::ROTATE_VALUES];
    for (uint j = 0; j < tail_biting_trellis::ROTATE_VALUES; j++) {
      values[j] = float(product[128u * row + first + j]);
    }
    tail_biting_trellis::butterflies_in_lanes(values, lane, 16u);
    if (row >= rows) {
      continue;
    }
    device bfloat* target = d + (ulong)(first_row + row) * output_row_stride + block0 + first;
    const float normalization = rsqrt(128.0f);
    for (uint j = 0; j < tail_biting_trellis::ROTATE_VALUES; j++) {
      target[j] = bfloat(values[j] * normalization * tail_biting_trellis::sign_of(output_signs, block0 + first + j));
    }
  }
}
