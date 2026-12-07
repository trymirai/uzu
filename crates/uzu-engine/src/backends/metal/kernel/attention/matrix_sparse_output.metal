#include <metal_stdlib>
#include "../common/dsl.h"
#include "../common/thread_context.h"
#include "../generated/attention.h"
#include "matrix_layout.h"
#include "matrix_mxu.h"

using namespace metal;

using Scratch = AttentionMatrixScratch<256, true, 4, true>;
constant constexpr uzu::ring::RingParams NO_RING = {};
constant constexpr uint NO_WINDOW = 0;

KERNEL(AttentionSparseOutput)(
    const device int8_t* query_codes,
    const device bfloat* query_scales,
    const device int8_t* key_codes,
    const device bfloat* key_scales,
    const device uchar* value_codes,
    const device bfloat* value_scales,
    device bfloat* output,
    const device bfloat* gate OPTIONAL(has_gate),
    const constant uint& gate_row_stride OPTIONAL(has_gate),
    const constant uzu::attention::AttnParams& params,
    const constant uint& query_tiles,
    const device int* selected_blocks,
    const constant uint& blocks_per_query,
    const bool has_gate SPECIALIZE,
    const uint num_kv_heads SPECIALIZE,
    const uint compression_ratio SPECIALIZE,
    threadgroup float probability_exchange[Scratch::EXCHANGE_FLOATS],
    threadgroup uint4 tile_scratch[Scratch::TILE_SCRATCH_VECTORS],
    threadgroup uint2 row_windows[Scratch::ROW_WINDOWS],
    const ThreadContext thread_context,
    const uint query_tile_index GROUPS(query_tiles),
    const uint kv_head_index GROUPS(num_kv_heads),
    const uint thread_index THREADS(4 * METAL_SIMD_SIZE)
) {
  attention_matrix_mxu<bfloat, 256, 4, true, true>(
      query_codes,
      query_scales,
      key_codes,
      key_scales,
      value_codes,
      value_scales,
      nullptr,
      NO_RING,
      NO_WINDOW,
      false,
      false,
      false,
      nullptr,
      nullptr,
      nullptr,
      output,
      gate,
      gate_row_stride,
      nullptr,
      params,
      query_tiles,
      1u,
      0u,
      params.q_len,
      false,
      false,
      false,
      has_gate,
      false,
      selected_blocks,
      blocks_per_query,
      compression_ratio,
      num_kv_heads,
      probability_exchange,
      row_windows,
      tile_scratch,
      thread_context,
      query_tile_index,
      kv_head_index
  );
}
