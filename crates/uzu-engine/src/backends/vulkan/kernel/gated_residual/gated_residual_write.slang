import definitions;

[[Kernel]] [[Public]] func GatedResidualWrite(
  Ptr<bf16, Access.ReadWrite> stream,
  Ptr<float, Access.Read> write_gates,
  Ptr<bf16, Access.Read> update,
  [[Specialize]] uint model_dim,
  [[Specialize]] uint stream_count,
  uint batch_dim,
  [[Axis("batch_dim * stream_count * model_dim", "256")]] uint position,
) {
  let row_stream = position / model_dim;
  let row = row_stream / stream_count;
  let channel = position % model_dim;
  let gate = write_gates[row_stream];
  stream[position] = bf16.fromFloat(stream[position].toFloat() + gate * update[row * model_dim + channel].toFloat());
}
