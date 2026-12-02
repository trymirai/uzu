import definitions;

// Not implemented on Vulkan: the engine reports tree verification as unsupported.
[[Variants("T", "bf16")]]
[[Kernel]] [[Public]]
func ConvStateAdvance<T: IStorageFloat>(
  Ptr<T, Access.Read> in_proj,
  Ptr<uint, Access.Read> accepted_indices,
  Ptr<float, Access.ReadWrite> conv_state,
  uint accepted_len,
  uint total_proj_dim,
  uint conv_dim,
  [[Axis("conv_dim", "64")]] uint channel,
) {
}
