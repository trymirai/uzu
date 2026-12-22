#include <metal_stdlib>
#include "../activation/activations.h"
#include "../common/defines.h"
#include "../common/dsl.h"

using namespace metal;

// output = rms_normalize_per_head(values * silu(gates)) * scales
PUBLIC KERNEL(GatedDeltaProductGateNorm)(
    const device float* values,
    const device bfloat* projected,
    const device float* scales,
    device bfloat* output,
    constant uint& num_heads,
    constant uint& value_head_dim,
    constant uint& gate_offset,
    constant uint& row_stride,
    constant float& norm_epsilon,
    constant uint& token_count,
    const uint token GROUPS(token_count),
    const uint head_group GROUPS(num_heads.div_ceil(8)),
    const uint lane THREADS(METAL_SIMD_SIZE),
    const uint head_in_group THREADS(8)
) {
  const uint head = head_group * 8 + head_in_group;
  if (head >= num_heads) {
    return;
  }
  const uint first = head * value_head_dim;
  const size_t row = size_t(token) * num_heads * value_head_dim;
  const device bfloat* gates = projected + size_t(token) * row_stride + gate_offset;
  const auto gated = [&](uint channel) { return values[row + channel] * activate_silu(float(gates[channel])); };
  float sum_of_squares = 0.0f;
  for (uint i = lane; i < value_head_dim; i += METAL_SIMD_SIZE) {
    const float value = gated(first + i);
    sum_of_squares += value * value;
  }
  const float inverse_rms = rsqrt(simd_sum(sum_of_squares) / float(value_head_dim) + norm_epsilon);
  for (uint i = lane; i < value_head_dim; i += METAL_SIMD_SIZE) {
    output[row + first + i] = bfloat(gated(first + i) * inverse_rms * scales[first + i]);
  }
}
