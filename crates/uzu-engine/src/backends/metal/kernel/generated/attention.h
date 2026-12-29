// Auto-generated from gpu_types/attention - do not edit manually
//
// Attention kernel parameter structs.
#pragma once

#include <metal_stdlib>
using namespace metal;

namespace uzu::attention {
// Parameters for the GEMM attention kernel.
//
// All strides are in **elements**, not bytes.
// Q/K/V/O are treated as 3D tensors with strides for:
// - `[0]` batch
// - `[1]` head (or kv-head for K/V)
// - `[2]` sequence (row stride for [seq, head_dim])
typedef struct {
  uint32_t q_strides[3];
  uint32_t k_strides[3];
  uint32_t v_strides[3];
  uint32_t o_strides[3];
  uint32_t gqa_factor;
  float scale;
  // Query length (suffix length)
  uint32_t q_len;
  // Key length (prefix + suffix)
  uint32_t k_len;
  // Absolute offset of the first query token in the full key sequence.
  // For LLM decode/prefill this is the segment prefix length.
  uint32_t q_off;
  // Key tiling: ceil(k_len / BK)
  uint32_t nk;
} AttnParams;

// Tiles of `kv_layout::TILE_KEYS` keys that one code format holds: `listed_count` listed ones, then, for INT8, a
// contiguous tail where the `i`-th tile is `i + tail_offset`. Sparse kernels get a bit per tile instead of a list, and
// `listed_count` is the number of bits.
typedef struct {
  uint32_t listed_count;
  // How many tiles the other format holds. All of them come before the tail.
  uint32_t tail_offset;
} KeyTiles;
} // namespace uzu::attention
