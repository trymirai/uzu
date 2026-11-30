#include <metal_stdlib>
#include "../common/dsl.h"

using namespace metal;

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
  // TODO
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
  // TODO
}

template <typename T>
VARIANTS(T, float, bfloat)
PUBLIC KERNEL(AttentionRelativeStates)(
    const device T* input,
    device float* output,
    constant uint& suffix_length,
    constant uint& input_row_stride,
    constant float& clip_threshold,
    constant float& clip_epsilon,
    constant uint& position_offset OPTIONAL(has_log_scaling),
    constant float& log_scaling_alpha OPTIONAL(has_log_scaling),
    constant uint& log_scaling_position_floor OPTIONAL(has_log_scaling),
    const uint num_heads SPECIALIZE,
    const uint num_channels SPECIALIZE,
    const bool has_log_scaling SPECIALIZE,
    const uint row AXIS(suffix_length * num_heads, 64)
) {
  // TODO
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
  // TODO
}
