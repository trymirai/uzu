import definitions;

[[Variants("T", "bf16")]]
[[Kernel]] [[Public]] func VisionHeadPadding<T: IStorageFloat>(
  Ptr<T, Access.Read> input,
  Ptr<T, Access.ReadWrite> output,
  uint input_head_dim,
  uint output_head_dim,
  uint length,
  [[Axis("length / 4", "256")]] uint output_index,
) {
  // Each thread copies 4 consecutive channels; the head widths must be multiples of 4
  let first_element = output_index * 4;
  let head = first_element / output_head_dim;
  let channel = first_element % output_head_dim;
  let vector = (input_head_dim & 3u) == 0u && (output_head_dim & 3u) == 0u;
  if (channel < input_head_dim) {
    let source = head * input_head_dim + channel;
    if (vector) {
      store_float4_aligned(output, first_element, load_float4_aligned(input, source));
      return;
    }
    [unroll]
    for (uint i = 0; i < 4; ++i) {
      output[first_element + i] = input[source + i];
    }
  } else if (vector) {
    store_float4_aligned(output, first_element, float4(0.0f));
  } else {
    [unroll]
    for (uint i = 0; i < 4; ++i) {
      output[first_element + i] = T.fromFloat(0.0f);
    }
  }
}
