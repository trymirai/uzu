#include "../common/dsl.h"
#include "../generated/gdn_conv.h"
#include "../generated/trie.h"
#include "head_state.h"

using uzu::gdn_conv::CONV_KERNEL_SIZE;
using uzu::gdn_conv::CONV_STATE_TAPS;
using uzu::trie::TrieNode;

#define MAX_TREE_DEPTH 64

// Convolves every node of a draft tree with its own ancestors, and with the committed inputs before the root. The
// channels past `conv_dim` are copied.
PUBLIC KERNEL(GatedDeltaProductTreeConv)(
    const device bfloat* projected,
    const device TrieNode* nodes,
    const device float* weight,
    const device float* state,
    device bfloat* convolved,
    constant uint& conv_dim,
    constant uint& row_stride,
    constant uint& node_count,
    const uint channel AXIS(row_stride, 256),
    const uint node AXIS(node_count, 1)
) {
  float value = float(projected[size_t(node) * row_stride + channel]);
  if (channel < conv_dim) {
    value *= weight[channel * CONV_KERNEL_SIZE + CONV_STATE_TAPS];
    int row = nodes[node].parent;
    for (uint tap = CONV_STATE_TAPS; tap-- > 0;) {
      // Rows -1, -2 and -3 are the committed inputs from newest to oldest.
      const float input = row < 0 ? state[channel * CONV_STATE_TAPS + uint(int(CONV_STATE_TAPS) + row)]
                                  : float(projected[size_t(row) * row_stride + channel]);
      value += weight[channel * CONV_KERNEL_SIZE + tap] * input;
      row = row < 0 ? row - 1 : nodes[row].parent;
    }
    value = activate_silu(value);
  }
  convolved[size_t(node) * row_stride + channel] = bfloat(value);
}

// Every node replays its path from the committed state, which stays as it was.
PUBLIC KERNEL(GatedDeltaProductTreeScan)(
    const device bfloat* convolved,
    const device TrieNode* nodes,
    const device float* a_log,
    const device float* dt_bias,
    const device float* state,
    device float* output,
    constant uint& num_heads,
    constant uint& row_stride,
    constant uint& node_count,
    const uint steps SPECIALIZE,
    const uint head GROUPS(num_heads),
    const uint node GROUPS(node_count),
    const uint lane THREADS(METAL_SIMD_SIZE),
    const uint row_group THREADS(VALUE_HEAD_DIM / ROWS_PER_SIMDGROUP)
) {
  uint path[MAX_TREE_DEPTH];
  uint depth = 0;
  for (int row = int(node); row >= 0 && depth < MAX_TREE_DEPTH; row = nodes[row].parent) {
    path[depth++] = uint(row);
  }
  HeadState h = HeadState::load(state, a_log, dt_bias, num_heads, steps, head, row_group, lane);
  while (depth > 0) {
    h.advance(convolved + size_t(path[--depth]) * row_stride);
  }
  const float4 result = h.read(convolved + size_t(node) * row_stride);
  if (lane == 0) {
    *reinterpret_cast<device float4*>(
        output + (size_t(node) * num_heads + head) * VALUE_HEAD_DIM + row_group * ROWS_PER_SIMDGROUP
    ) = result;
  }
}

// Shifts the inputs of the accepted nodes into the conv state.
PUBLIC KERNEL(GatedDeltaProductConvAccept)(
    const device bfloat* projected,
    const device uint* accepted,
    device float* state,
    constant uint& row_stride,
    constant uint& accepted_count,
    constant uint& conv_dim,
    const uint channel AXIS(conv_dim, 256)
) {
  device float* taps = state + channel * CONV_STATE_TAPS;
  float shifted[CONV_STATE_TAPS];
  for (uint tap = 0; tap < CONV_STATE_TAPS; ++tap) {
    const uint source = accepted_count + tap;
    shifted[tap] = source < CONV_STATE_TAPS
                       ? taps[source]
                       : float(projected[size_t(accepted[source - CONV_STATE_TAPS]) * row_stride + channel]);
  }
  for (uint tap = 0; tap < CONV_STATE_TAPS; ++tap) {
    taps[tap] = shifted[tap];
  }
}
