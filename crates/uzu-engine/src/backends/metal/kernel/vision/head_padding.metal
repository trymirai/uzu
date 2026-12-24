#include <metal_stdlib>
#include "../common/defines.h"
#include "../common/dsl.h"

#define VALUES_PER_LANE 4

// Copies attention heads between two head widths:
// a wider output head is zero-padded, a narrower one keeps the leading channels.
//
// Example: 2 heads, input_head_dim 4, output_head_dim 8:
//   input  row: a b c d │ e f g h
//   output row: a b c d 0 0 0 0 │ e f g h 0 0 0 0
//
// @param input            — heads [rows, head_count * input_head_dim]
// @param output           — heads [rows, head_count * output_head_dim]
// @param input_head_dim   — head width of the input
// @param output_head_dim  — head width of the output
// @param length           — number of elements in output, one thread per VALUES_PER_LANE consecutive channels
template <typename T>
VARIANTS(T, bfloat)
REQUIRE(input_head_dim % VALUES_PER_LANE == 0)
REQUIRE(output_head_dim % VALUES_PER_LANE == 0)
PUBLIC KERNEL(VisionHeadPadding)(
    const device T* input,
    device T* output,
    constant uint& input_head_dim,
    constant uint& output_head_dim,
    constant uint& length,
    const uint output_index AXIS(length / VALUES_PER_LANE, 256)
) {
  const uint first_element = output_index * VALUES_PER_LANE;
  const uint head = first_element / output_head_dim;
  const uint channel = first_element % output_head_dim;

  vec<T, VALUES_PER_LANE> values = vec<T, VALUES_PER_LANE>(T(0));
  if (channel < input_head_dim) {
    values = *reinterpret_cast<const device vec<T, VALUES_PER_LANE>*>(input + size_t(head) * input_head_dim + channel);
  }
  *reinterpret_cast<device vec<T, VALUES_PER_LANE>*>(output + first_element) = values;
}
