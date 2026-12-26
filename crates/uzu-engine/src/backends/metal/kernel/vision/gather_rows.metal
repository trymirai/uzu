#include <metal_stdlib>
#include "../common/defines.h"
#include "../common/dsl.h"

#define VALUES_PER_LANE 4

// Reorders rows of a matrix: row `i` of the output is row `row_indices[i]` of the input
//
// @param input        — matrix [rows, row_size]
// @param row_indices  — input row of each output row
// @param output       — matrix [rows, row_size]
// @param row_size     — number of elements in a row
// @param row_count    — number of rows in output, one thread per VALUES_PER_LANE consecutive elements of a row
template <typename T>
VARIANTS(T, bfloat)
REQUIRE(row_size % VALUES_PER_LANE == 0)
PUBLIC KERNEL(VisionGatherRows)(
    const device T* input,
    const device uint* row_indices,
    device T* output,
    constant uint& row_size,
    constant uint& row_count,
    const uint channel_index AXIS(row_size / VALUES_PER_LANE, 128),
    const uint row AXIS(row_count, 1)
) {
  const uint channel = channel_index * VALUES_PER_LANE;
  const size_t source = static_cast<size_t>(row_indices[row]) * row_size + channel;
  const size_t destination = static_cast<size_t>(row) * row_size + channel;
  const device auto* input_ptr = reinterpret_cast<const device vec<T, VALUES_PER_LANE>*>(input + source);
  device auto* output_ptr = reinterpret_cast<device vec<T, VALUES_PER_LANE>*>(output + destination);
  *output_ptr = *input_ptr;
}
