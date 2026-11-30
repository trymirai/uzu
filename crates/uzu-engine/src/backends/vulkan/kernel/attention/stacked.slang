import definitions;

float log_scale(uint position, float alpha, uint position_floor) {
  return 1.0 + alpha * log(max((float(position) + 1.0) / float(position_floor), 1.0));
}

[[Variants("T", "float, bf16")]]
[[Kernel]] [[Public]]
func AttentionKeyValueConv<T: IStorageFloat>(
  Ptr<T, Access.Read> input,
  [[Optional("has_taps")]] Ptr<T, Access.Read> taps,
  Ptr<float, Access.Read> weights,
  [[Optional("has_biases")]] Ptr<float, Access.Read> biases,
  [[Optional("has_state")]] Ptr<float, Access.Read> tail,
  Ptr<T, Access.ReadWrite> output,
  uint suffix_length,
  uint input_row_stride,
  [[Optional("has_taps")]] uint taps_row_stride,
  uint output_row_stride,
  [[Axis("suffix_length", "1")]] uint token,
  [[Axis("channels", "256")]] uint channel,
  [[Specialize]] uint channels,
  [[Specialize]] uint kernel_size,
  [[Specialize]] uint group_size,
  [[Specialize]] bool has_taps,
  [[Specialize]] bool has_biases,
  [[Specialize]] bool has_state,
) {
  let history = kernel_size - 1;
  var sum = has_biases ? biases[channel] : 0.0;
  for (uint tap = 0; tap < kernel_size; tap++) {
    // Tap `kernel_size - 1` is the current token; earlier taps reach into the tail.
    let context_index = token + tap;
    var value = 0.0;
    if (context_index >= history) {
      value = input[(context_index - history) * input_row_stride + channel].toFloat();
    } else if (has_state) {
      value = tail[context_index * channels + channel];
    }
    var weight = weights[channel * kernel_size + tap];
    if (has_taps) {
      weight += taps[token * taps_row_stride + channel / group_size * kernel_size + tap].toFloat();
    }
    sum = fma(value, weight, sum);
  }
  output[token * output_row_stride + channel] = T.fromFloat(sum);
}

[[Variants("T", "float, bf16")]]
[[Kernel]] [[Public]]
func AttentionKeyValueConvAdvance<T: IStorageFloat>(
  Ptr<float, Access.ReadWrite> tail,
  Ptr<T, Access.Read> input,
  uint suffix_length,
  uint input_row_stride,
  [[Axis("channels", "256")]] uint channel,
  [[Specialize]] uint channels,
  [[Specialize]] uint kernel_size,
) {
  let history = kernel_size - 1;
  // Ascending rows only read rows at or after the one they write, so the shift is safe in place.
  for (uint row = 0; row < history; row++) {
    let source = row + suffix_length;
    tail[row * channels + channel] = source < history ? tail[source * channels + channel]
                                                      : input[(source - history) * input_row_stride + channel].toFloat();
  }
}

[[Variants("T", "float, bf16")]]
[[Kernel]] [[Public]]
func AttentionRelativeLogits<T: IStorageFloat>(
  Ptr<T, Access.Read> input,
  Ptr<float, Access.Read> profiles,
  Ptr<bf16, Access.ReadWrite> output,
  uint suffix_length,
  uint input_row_stride,
  uint relative_extent,
  float clip_threshold,
  float clip_epsilon,
  [[Optional("has_log_scaling")]] uint position_offset,
  [[Optional("has_log_scaling")]] float log_scaling_alpha,
  [[Optional("has_log_scaling")]] uint log_scaling_position_floor,
  [[Axis("suffix_length * num_heads", "1")]] uint row,
  [[Axis("relative_extent", "256")]] uint distance,
  [[Specialize]] uint num_heads,
  [[Specialize]] uint num_channels,
  [[Specialize]] bool has_log_scaling,
) {
  let token = row / num_heads;
  let head = row % num_heads;
  let states = token * input_row_stride + head * num_channels;
  var squares = 0.0;
  for (uint channel = 0; channel < num_channels; channel++) {
    let state = input[states + channel].toFloat();
    squares = fma(state, state, squares);
  }
  var factor = min(clip_threshold / (sqrt(squares) + clip_epsilon), 1.0);
  if (has_log_scaling) {
    factor *= log_scale(position_offset + token, log_scaling_alpha, log_scaling_position_floor);
  }
  var logit = 0.0;
  for (uint channel = 0; channel < num_channels; channel++) {
    logit = fma(input[states + channel].toFloat() * factor, profiles[channel * relative_extent + distance], logit);
  }
  output[row * relative_extent + distance] = bf16.fromFloat(logit);
}

[[Kernel]] [[Public]]
func AttentionQueryLogScaling(
  Ptr<bf16, Access.ReadWrite> query_scales,
  uint suffix_length,
  uint num_q_heads,
  uint position_offset,
  float alpha,
  uint position_floor,
  [[Axis("num_q_heads * suffix_length", "256")]] uint row,
) {
  let token = row % suffix_length;
  query_scales[row] =
    bf16.fromFloat(query_scales[row].toFloat() * log_scale(position_offset + token, alpha, position_floor));
}
