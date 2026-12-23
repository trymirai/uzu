import definitions;
import generated.trie;

[[Variants("T", "bf16")]]
[[Kernel]] [[Public]]
func StatefulCausalConv<T: IStorageFloat>(
  Ptr<T, Access.Read> input,
  [[Optional("has_taps")]] Ptr<T, Access.Read> taps,
  Ptr<float, Access.Read> weights,
  [[Optional("has_biases")]] Ptr<float, Access.Read> biases,
  Ptr<float, Access.ReadWrite> tail,
  [[Optional("has_trie")]] Ptr<TrieNode, Access.Read> trie,
  [[Optional("has_trie")]] Ptr<float, Access.ReadWrite> node_states,
  Ptr<T, Access.ReadWrite> output,
  uint suffix_length,
  uint input_row_stride,
  [[Optional("has_taps")]] uint taps_row_stride,
  uint output_row_stride,
  [[Axis("suffix_length.div_ceil(kernel_size - 1)", "1")]] uint tile,
  [[Axis("channels", "256")]] uint channel,
  [[Specialize]] uint channels,
  [[Specialize]] uint kernel_size,
  [[Specialize]] bool has_taps,
  [[Specialize]] [[Optional("has_taps")]] uint group_size,
  [[Specialize]] bool has_biases,
  [[Specialize]] bool has_trie,
) {
  let history = kernel_size - 1;
  let first_token = tile * history;
  for (uint token = first_token; token < min(first_token + history, suffix_length); token++) {
    var sum = has_biases ? biases[channel] : 0.0;
    for (uint tap = 0; tap < kernel_size; tap++) {
      var weight = weights[channel * kernel_size + tap];
      if (has_taps) {
        weight += taps[token * taps_row_stride + channel / group_size * kernel_size + tap].toFloat();
      }
      sum = fma(stateful_causal_conv_context(input, tail, trie, token, tap, channel, history, channels, input_row_stride, has_trie), weight, sum);
    }
    output[token * output_row_stride + channel] = T.fromFloat(sum);
    if (has_trie) {
      for (uint row = 0; row < history; row++) {
        node_states[(token * history + row) * channels + channel] = stateful_causal_conv_context(
          input, tail, trie, token, row + 1, channel, history, channels, input_row_stride, has_trie
        );
      }
    }
  }
  if (!has_trie && tile == 0) {
    for (uint row = 0; row < history; row++) {
      tail[row * channels + channel] = stateful_causal_conv_context(
        input, tail, trie, suffix_length - 1, row + 1, channel, history, channels, input_row_stride, has_trie
      );
    }
  }
}

float stateful_causal_conv_context<T: IStorageFloat>(
  Ptr<T, Access.Read> input,
  Ptr<float, Access.ReadWrite> tail,
  Ptr<TrieNode, Access.Read> trie,
  uint token,
  uint tap,
  uint channel,
  uint history,
  uint channels,
  uint input_row_stride,
  bool has_trie
) {
  let index = (has_trie ? trie[token].height : token) + tap;
  if (index < history) {
    return tail[index * channels + channel];
  }
  var row = index - history;
  if (has_trie) {
    row = token;
    for (uint step = tap; step < history; step++) {
      row = uint(trie[row].parent);
    }
  }
  return input[row * input_row_stride + channel].toFloat();
}
