import definitions;

[[Variants("T", "float, bf16")]]
[[Kernel]] [[Public]]
func StatefulCausalConv<T: IStorageFloat>(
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
func StatefulCausalConvAdvance<T: IStorageFloat>(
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
