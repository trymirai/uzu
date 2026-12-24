import definitions;

[[Variants("T", "bf16")]]
[[Kernel]] [[Public]] func VisionGatherRows<T: IStorageFloat>(
  Ptr<T, Access.Read> input,
  Ptr<uint, Access.Read> row_indices,
  Ptr<T, Access.ReadWrite> output,
  uint row_size,
  uint length,
  [[Axis("length / 4", "256")]] uint output_index,
) {
  // Each thread copies 4 consecutive elements; row_size must be a multiple of 4
  let first_element = output_index * 4;
  let source = row_indices[first_element / row_size] * row_size + first_element % row_size;
  store_float4_aligned(output, first_element, load_float4_aligned(input, source));
}
