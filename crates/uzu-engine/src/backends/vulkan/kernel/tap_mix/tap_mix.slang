import definitions;

[[Variants("T", "float, half, bf16")]]
[[Kernel]] [[Public]] func TapMix<T: IStorageFloat>(
  Ptr<T, Access.Read> taps,
  Ptr<float, Access.Read> tap_weights,
  Ptr<float, Access.ReadWrite> output,
  uint tap_count,
  uint model_dim,
  uint length,
  [[Axis("length", "256")]] uint position,
) {
  let row = position / model_dim;
  let channel = position % model_dim;
  var sum = 0.0;
  for (uint tap = 0; tap < tap_count; ++tap) {
    sum += taps[(row * tap_count + tap) * model_dim + channel].toFloat() * tap_weights[tap * model_dim + channel];
  }
  output[position] = sum;
}
