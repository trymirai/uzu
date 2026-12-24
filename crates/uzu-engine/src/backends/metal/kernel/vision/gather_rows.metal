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
// @param length       — number of elements in output, one thread per VALUES_PER_LANE consecutive elements
template <typename T>
VARIANTS(T, bfloat)
REQUIRE(row_size % VALUES_PER_LANE == 0)
PUBLIC KERNEL(VisionGatherRows)(
    const device T* input,
    const device uint* row_indices,
    device T* output,
    constant uint& row_size,
    constant uint& length,
    const uint output_index AXIS(length / VALUES_PER_LANE, 256)
) {
  const uint first_element = output_index * VALUES_PER_LANE;
  const uint row = first_element / row_size;
  const uint channel = first_element % row_size;
  const size_t source = static_cast<size_t>(row_indices[row]) * row_size + channel;
  const device auto* input_ptr = reinterpret_cast<const device vec<T, VALUES_PER_LANE>*>(input + source);
  device auto* output_ptr = reinterpret_cast<device vec<T, VALUES_PER_LANE>*>(output + first_element);
  *output_ptr = *input_ptr;
}
