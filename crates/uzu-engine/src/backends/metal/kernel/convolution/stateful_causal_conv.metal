#include <metal_stdlib>
#include "../common/dsl.h"

using namespace metal;

template <typename T>
VARIANTS(T, float, bfloat)
PUBLIC KERNEL(StatefulCausalConv)(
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
PUBLIC KERNEL(StatefulCausalConvAdvance)(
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
