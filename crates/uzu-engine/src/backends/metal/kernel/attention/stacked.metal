#include <metal_stdlib>
#include "../common/dsl.h"

using namespace metal;

static inline float log_scale(uint position, float alpha, uint position_floor) {
  return 1.0f + alpha * precise::log(max((float(position) + 1.0f) / float(position_floor), 1.0f));
}

template <typename T>
VARIANTS(T, float, bfloat)
PUBLIC KERNEL(AttentionRelativeLogits)(
    const device T* input,
    const device float* profiles,
    device bfloat* output,
    constant uint& suffix_length,
    constant uint& input_row_stride,
    constant uint& relative_extent,
    constant float& clip_threshold,
    constant float& clip_epsilon,
    constant uint& position_offset OPTIONAL(has_log_scaling),
    constant float& log_scaling_alpha OPTIONAL(has_log_scaling),
    constant uint& log_scaling_position_floor OPTIONAL(has_log_scaling),
    const uint num_heads SPECIALIZE,
    const uint num_channels SPECIALIZE,
    const bool has_log_scaling SPECIALIZE,
    const uint row AXIS(suffix_length * num_heads, 1),
    const uint distance AXIS(relative_extent, 256)
) {
  const uint token = row / num_heads;
  const uint head = row % num_heads;
  const device T* states = input + size_t(token) * input_row_stride + head * num_channels;
  float squares = 0.0f;
  for (uint channel = 0; channel < num_channels; ++channel) {
    const float state = float(states[channel]);
    squares = fma(state, state, squares);
  }
  float factor = min(clip_threshold / (precise::sqrt(squares) + clip_epsilon), 1.0f);
  if (has_log_scaling) {
    factor *= log_scale(position_offset + token, log_scaling_alpha, log_scaling_position_floor);
  }
  float logit = 0.0f;
  for (uint channel = 0; channel < num_channels; ++channel) {
    logit = fma(float(states[channel]) * factor, profiles[channel * relative_extent + distance], logit);
  }
  output[size_t(row) * relative_extent + distance] = bfloat(logit);
}

PUBLIC KERNEL(AttentionQueryLogScaling)(
    device bfloat* query_scales,
    constant uint& suffix_length,
    constant uint& num_q_heads,
    constant uint& position_offset,
    constant float& alpha,
    constant uint& position_floor,
    const uint row AXIS(num_q_heads* suffix_length, 256)
) {
  const uint token = row % suffix_length;
  query_scales[row] = bfloat(float(query_scales[row]) * log_scale(position_offset + token, alpha, position_floor));
}
