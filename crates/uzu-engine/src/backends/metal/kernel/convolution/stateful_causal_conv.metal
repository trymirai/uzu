#include <metal_stdlib>
#include "../common/dsl.h"
#include "../generated/trie.h"

using namespace metal;

template <typename T>
VARIANTS(T, bfloat)
PUBLIC KERNEL(StatefulCausalConv)(
    const device T* input,
    const device T* taps OPTIONAL(has_taps),
    const device float* weights,
    const device float* biases OPTIONAL(has_biases),
    device float* tail,
    const device uzu::trie::TrieNode* trie OPTIONAL(has_trie),
    device float* node_states OPTIONAL(has_trie),
    device T* output,
    constant uint& suffix_length,
    constant uint& input_row_stride,
    constant uint& taps_row_stride OPTIONAL(has_taps),
    constant uint& output_row_stride,
    const uint channels SPECIALIZE,
    const uint kernel_size SPECIALIZE,
    const bool has_taps SPECIALIZE,
    const uint group_size SPECIALIZE_IF(has_taps),
    const bool has_biases SPECIALIZE,
    const bool has_trie SPECIALIZE,
    const uint tile AXIS(suffix_length.div_ceil(kernel_size - 1), 1),
    const uint channel AXIS(channels, 256)
) {
  const uint history = kernel_size - 1u;
  const auto context = [&](uint token, uint tap) {
    const uint index = (has_trie ? trie[token].height : token) + tap;
    if (index < history) {
      return tail[index * channels + channel];
    }
    uint row = index - history;
    if (has_trie) {
      row = token;
      for (uint step = tap; step < history; ++step) {
        row = uint(trie[row].parent);
      }
    }
    return float(input[size_t(row) * input_row_stride + channel]);
  };
  const uint first_token = tile * history;
  for (uint token = first_token; token < min(first_token + history, suffix_length); ++token) {
    float sum = has_biases ? biases[channel] : 0.0f;
    for (uint tap = 0; tap < kernel_size; ++tap) {
      float weight = weights[channel * kernel_size + tap];
      if (has_taps) {
        weight += float(taps[size_t(token) * taps_row_stride + channel / group_size * kernel_size + tap]);
      }
      sum = fma(context(token, tap), weight, sum);
    }
    output[size_t(token) * output_row_stride + channel] = T(sum);
    if (has_trie) {
      for (uint row = 0; row < history; ++row) {
        node_states[(size_t(token) * history + row) * channels + channel] = context(token, row + 1u);
      }
    }
  }
  if (!has_trie && tile == 0) {
    for (uint row = 0; row < history; ++row) {
      tail[row * channels + channel] = context(suffix_length - 1u, row + 1u);
    }
  }
}
