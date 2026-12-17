import definitions;

[[Variants("T", "float, half, bf16")]]
[[Variants("BiasT", "float, half, bf16")]]
[[Kernel]] [[Public]] func TensorAddBias<T: IStorageFloat, BiasT: IStorageFloat>(
  [[Optional("!in_place")]] Ptr<T, Access.Read> input,
  Ptr<BiasT, Access.Read> bias,
  Ptr<T, Access.ReadWrite> output,
  uint num_cols,
  uint length,
  [[Axis("length", "256")]] uint position,
  [[Specialize]] bool in_place,
) {
  let value = in_place_load(input, output, position, in_place);
  output[position] = T.fromFloat(value + bias[position % num_cols].toFloat());
}
