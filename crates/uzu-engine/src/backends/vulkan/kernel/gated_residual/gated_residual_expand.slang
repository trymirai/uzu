import definitions;

[[Kernel]] [[Public]] func GatedResidualExpand(
  Ptr<bf16, Access.Read> input,
  Ptr<bf16, Access.ReadWrite> output,
  [[Specialize]] uint model_dim,
  [[Specialize]] uint stream_count,
  uint batch_dim,
  [[Axis("batch_dim * stream_count * model_dim", "256")]] uint position,
) {
  let row = position / (stream_count * model_dim);
  output[position] = input[row * model_dim + position % model_dim];
}
