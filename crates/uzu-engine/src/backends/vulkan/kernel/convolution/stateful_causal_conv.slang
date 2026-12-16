import definitions;

[[Variants("T", "bf16")]]
[[Kernel]] [[Public]]
func StatefulCausalConv<T: IStorageFloat>(
  Ptr<T, Access.Read> input,
  [[Optional("has_taps")]] Ptr<T, Access.Read> taps,
  Ptr<float, Access.Read> weights,
  [[Optional("has_biases")]] Ptr<float, Access.Read> biases,
  Ptr<float, Access.ReadWrite> tail,
  Ptr<T, Access.ReadWrite> output,
  uint suffix_length,
  uint input_row_stride,
  [[Optional("has_taps")]] uint taps_row_stride,
  uint output_row_stride,
  [[Axis("suffix_length.div_ceil(kernel_size - 1)", "1")]] uint tile,
  [[Axis("channels", "256")]] uint channel,
  [[Specialize]] uint channels,
  [[Specialize]] uint kernel_size,
  [[Specialize]] bool has_taps,
  [[Specialize]] [[Optional("has_taps")]] uint group_size,
  [[Specialize]] bool has_biases,
) {
  let history = kernel_size - 1;
  let first_token = tile * history;
  for (uint token = first_token; token < min(first_token + history, suffix_length); token++) {
    var sum = has_biases ? biases[channel] : 0.0;
    for (uint tap = 0; tap < kernel_size; tap++) {
      var weight = weights[channel * kernel_size + tap];
      if (has_taps) {
        weight += taps[token * taps_row_stride + channel / group_size * kernel_size + tap].toFloat();
      }
      let index = token + tap;
      let value = index < history ? tail[index * channels + channel]
                                  : input[(index - history) * input_row_stride + channel].toFloat();
      sum = fma(value, weight, sum);
    }
    output[token * output_row_stride + channel] = T.fromFloat(sum);
  }
  if (tile == 0) {
    for (uint row = 0; row < history; row++) {
      let source = row + suffix_length;
      tail[row * channels + channel] = source < history ? tail[source * channels + channel]
                                                        : input[(source - history) * input_row_stride + channel].toFloat();
    }
  }
}
