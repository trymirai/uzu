#include <metal_stdlib>
#include "../common/dsl.h"
#include "../common/vector_access.h"

#define ELEMENTS_PER_THREAD 4

template <typename T>
VARIANTS(T, float, bfloat)
REQUIRE(length % ELEMENTS_PER_THREAD == 0)
REQUIRE(!has_bias || num_cols % ELEMENTS_PER_THREAD == 0)
PUBLIC KERNEL(TensorAddScale)(
    const device T* input OPTIONAL(!in_place),
    const device T* bias OPTIONAL(has_bias),
    device T* output,
    constant uint& num_cols,
    constant uint& length,
    constant float& scale,
    const uint position AXIS(length / ELEMENTS_PER_THREAD, 32),
    const bool in_place SPECIALIZE,
    const bool has_bias SPECIALIZE
) {
  if (in_place) {
    input = output;
  }
  const uint first = position * ELEMENTS_PER_THREAD;
  float4 value = float4(load_vec4(input + first));
  if (has_bias) {
    value += float4(load_vec4(bias + first % num_cols));
  }
  store_vec4(output + first, value * scale);
}
