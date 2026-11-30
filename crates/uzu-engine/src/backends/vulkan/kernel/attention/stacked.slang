import definitions;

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
  // TODO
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
  // TODO
}

[[Variants("T", "float, bf16")]]
[[Kernel]] [[Public]]
func AttentionRelativeStates<T: IStorageFloat>(
  Ptr<T, Access.Read> input,
  Ptr<float, Access.ReadWrite> output,
  uint suffix_length,
  uint input_row_stride,
  float clip_threshold,
  float clip_epsilon,
  [[Optional("has_log_scaling")]] uint position_offset,
  [[Optional("has_log_scaling")]] float log_scaling_alpha,
  [[Optional("has_log_scaling")]] uint log_scaling_position_floor,
  [[Axis("suffix_length * num_heads", "64")]] uint row,
  [[Specialize]] uint num_heads,
  [[Specialize]] uint num_channels,
  [[Specialize]] bool has_log_scaling,
) {
  // TODO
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
  // TODO
}
