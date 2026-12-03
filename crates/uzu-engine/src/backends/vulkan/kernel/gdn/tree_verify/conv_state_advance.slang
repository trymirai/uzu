import definitions;
import generated.gdn_conv;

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
  float old_state[CONV_STATE_TAPS];
  [unroll]
  for (uint tap = 0; tap < CONV_STATE_TAPS; tap++) {
    old_state[tap] = conv_state[channel * CONV_STATE_TAPS + tap];
  }
  [unroll]
  for (uint tap = 0; tap < CONV_STATE_TAPS; tap++) {
    let position = accepted_len + tap;
    conv_state[channel * CONV_STATE_TAPS + tap] = position < CONV_STATE_TAPS
      ? old_state[position]
      : in_proj[accepted_indices[position - CONV_STATE_TAPS] * total_proj_dim + channel].toFloat();
  }
}
