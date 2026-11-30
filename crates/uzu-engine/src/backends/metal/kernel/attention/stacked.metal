#include <metal_stdlib>
#include "../common/dsl.h"

using namespace metal;

static inline float log_scale(uint position, float alpha, uint position_floor) {
  return 1.0f + alpha * precise::log(max((float(position) + 1.0f) / float(position_floor), 1.0f));
}

template <typename T>
VARIANTS(T, float, bfloat)
PUBLIC KERNEL(AttentionKeyValueConv)(
    const device T* input,
    const device T* taps OPTIONAL(has_taps),
    const device float* weights,
    const device float* biases OPTIONAL(has_biases),
    const device float* tail OPTIONAL(has_state),
    device T* output,
    constant uint& suffix_length,
    constant uint& input_row_stride,
    constant uint& taps_row_stride OPTIONAL(has_taps),
    constant uint& output_row_stride,
    const uint channels SPECIALIZE,
    const uint kernel_size SPECIALIZE,
    const uint group_size SPECIALIZE,
    const bool has_taps SPECIALIZE,
    const bool has_biases SPECIALIZE,
    const bool has_state SPECIALIZE,
    const uint token AXIS(suffix_length, 1),
    const uint channel AXIS(channels, 256)
) {
  const uint history = kernel_size - 1u;
  float sum = has_biases ? biases[channel] : 0.0f;
  for (uint tap = 0; tap < kernel_size; ++tap) {
    // Tap `kernel_size - 1` is the current token; earlier taps reach into the tail.
    const uint context_index = token + tap;
    float value;
    if (context_index >= history) {
      value = float(input[size_t(context_index - history) * input_row_stride + channel]);
    } else {
      value = has_state ? tail[context_index * channels + channel] : 0.0f;
    }
    float weight = weights[channel * kernel_size + tap];
    if (has_taps) {
      weight += float(taps[size_t(token) * taps_row_stride + channel / group_size * kernel_size + tap]);
    }
    sum = fma(value, weight, sum);
  }
  output[size_t(token) * output_row_stride + channel] = T(sum);
}

template <typename T>
VARIANTS(T, float, bfloat)
PUBLIC KERNEL(AttentionKeyValueConvAdvance)(
    device float* tail,
    const device T* input,
    constant uint& suffix_length,
    constant uint& input_row_stride,
    const uint channels SPECIALIZE,
    const uint kernel_size SPECIALIZE,
    const uint channel AXIS(channels, 256)
) {
  const uint history = kernel_size - 1u;
  // Ascending rows only read rows at or after the one they write, so the shift is safe in place.
  for (uint row = 0; row < history; ++row) {
    const uint source = row + suffix_length;
    tail[row * channels + channel] = source < history
                                         ? tail[source * channels + channel]
                                         : float(input[size_t(source - history) * input_row_stride + channel]);
  }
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
