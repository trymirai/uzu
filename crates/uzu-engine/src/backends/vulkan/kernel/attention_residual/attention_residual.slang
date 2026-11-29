import definitions;

static const uint ATTN_RES_READ_THREADS = 1024;

[[Variants("SourceT", "float, half, bf16")]]
[[Variants("OutputT", "float, half, bf16")]]
[[Kernel]] [[Public]]
func AttnResRead<SourceT: IStorageFloat, OutputT: IStorageFloat>(
  Ptr<SourceT, Access.Read> sources,
  Ptr<float, Access.Read> queries,
  Ptr<OutputT, Access.ReadWrite> output,
  uint source_row_count,
  uint row_offset,
  uint row_count,
  uint source_count,
  uint model_dim,
  float epsilon,
  [[Specialize]] uint query_count,
  [[Groups("row_count")]] uint row,
  [[Threads("1024")]] uint thread_in_row,
) {
  static_assert(ATTN_RES_READ_THREADS == 1024, "Threads(1024)");
  // TODO
}

// Blends a message from the previous loop pass into a sublayer input, per row and channel:
// `output = (1 - tanh(forget)) * input + tanh(gain) * message`, where
// `[forget, gain] = forget_gain · (input_low_rank + message_low_rank)` contracted over `rank`.
//
// `input`, `message` and `output` are `[row_count, model_dim]`.
// `input_low_rank` is `[row_count, input_low_rank_stride]` and only its first `rank` columns are
// read, so one gate can read its slice of a projection fused across gates.
// `message_low_rank` is `[row_count, rank]`. `forget_gain` is `[2, model_dim, rank]`.
[[Variants("ReadT", "float, half, bf16")]]
[[Variants("T", "float, half, bf16")]]
[[Kernel]] [[Public]]
func AttnResMessageGate<ReadT: IStorageFloat, T: IStorageFloat>(
  Ptr<ReadT, Access.Read> input,
  Ptr<ReadT, Access.Read> message,
  Ptr<T, Access.Read> input_low_rank,
  Ptr<T, Access.Read> message_low_rank,
  Ptr<float, Access.Read> forget_gain,
  Ptr<T, Access.ReadWrite> output,
  uint row_count,
  uint model_dim,
  uint rank,
  uint input_low_rank_stride,
  [[Axis("row_count * model_dim", "256")]] uint position,
) {
  // TODO
}
