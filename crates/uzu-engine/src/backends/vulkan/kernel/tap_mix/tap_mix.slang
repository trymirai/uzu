import definitions;

[[Variants("T", "bf16")]]
[[Kernel]] [[Public]] func TapMix<T: IStorageFloat>(
  Ptr<T, Access.Read> taps,
  Ptr<float, Access.Read> tap_weights,
  Ptr<float, Access.ReadWrite> output,
  uint tap_count,
  uint model_dim,
  uint vector_count,
  [[Axis("vector_count", "256")]] uint position,
) {
  let vectors_per_row = model_dim / 4;
  let row = position / vectors_per_row;
  let channel = (position % vectors_per_row) * 4;
  for (uint lane = 0; lane < 4; ++lane) {
    var sum = 0.0;
    for (uint tap = 0; tap < tap_count; ++tap) {
      sum += taps[(row * tap_count + tap) * model_dim + channel + lane].toFloat()
        * tap_weights[tap * model_dim + channel + lane];
    }
    output[position * 4 + lane] = sum;
  }
}
