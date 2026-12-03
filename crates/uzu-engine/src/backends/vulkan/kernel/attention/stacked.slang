import definitions;

float log_scale(uint position, float alpha, uint position_floor) {
  return 1.0 + alpha * log(max((float(position) + 1.0) / float(position_floor), 1.0));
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
