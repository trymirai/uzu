import definitions;

[[Variants("T", "bf16")]]
[[Kernel]] [[Public]] func VisionGatherRows<T: IStorageFloat>(
  Ptr<T, Access.Read> input,
  Ptr<uint, Access.Read> row_indices,
  Ptr<T, Access.ReadWrite> output,
  uint row_size,
  uint row_count,
  [[Axis("row_size / 4", "128")]] uint channel_index,
  [[Axis("row_count", "1")]] uint row,
) {
  // Each thread copies 4 consecutive elements; row_size must be a multiple of 4
  let channel = channel_index * 4;
  let source = row_indices[row] * row_size + channel;
  store_float4_aligned(output, row * row_size + channel, load_float4_aligned(input, source));
}
