import definitions;
import generated.activation_type;
import generated.trie;

// Not implemented on Vulkan: the engine reports tree verification as unsupported.
[[Variants("T", "bf16")]]
[[Variants("TOKENS", "8, 16, 32")]]
[[Kernel]] [[Public]]
func TreeVerify<T: IStorageFloat, let TOKENS: uint>(
  Ptr<T, Access.Read> in_proj,
  Ptr<float, Access.Read> conv_weight,
  [[Optional("has_bias")]] Ptr<float, Access.Read> bias,
  Ptr<float, Access.Read> base_state,
  Ptr<float, Access.Read> a_log,
  Ptr<float, Access.Read> dt_bias,
  Ptr<TrieNode, Access.Read> trie,
  Ptr<float, Access.Read> h0,
  Ptr<float, Access.Read> norm_weight,
  Ptr<T, Access.ReadWrite> o,
  Ptr<T, Access.ReadWrite> k_out,
  Ptr<T, Access.ReadWrite> v_out,
  Ptr<float, Access.ReadWrite> beta_out,
  Ptr<float, Access.ReadWrite> log_decay_out,
  float norm_epsilon,
  float activation_alpha,
  uint tree_size,
  uint num_k_heads,
  uint num_v_heads,
  uint head_v_dim,
  [[Groups("num_v_heads")]] uint hv_idx,
  [[Threads("32")]] uint thread_idx,
  [[Specialize]] bool has_bias,
  [[Specialize]] ActivationType act_type,
) {
}
