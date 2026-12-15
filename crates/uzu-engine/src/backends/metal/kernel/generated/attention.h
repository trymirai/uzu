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

enum class SparseLayerStage : uint32_t {
  IndexPrepare = 0,
  Score = 1,
  Prepare = 2,
  Matrix = 3,
  Combine = 4,
  SelectCount = 5,
  SelectWrite = 6,
};

// Words between two counters of AttentionSparseLayer: each sits on a cache line of its own.
static constant constexpr uint32_t COUNTER_STRIDE = 16;

// Splits beyond this lose (b4: 30 splits +1.3 us, 32 +2 us), and the combine holds one partial pair per split in registers.
static constant constexpr uint32_t SPARSE_LAYER_MAX_SPLITS = 24;

static constant constexpr uint32_t SELECT_BUCKETS = 256;

static constant constexpr uint32_t SELECT_CHUNK_COLUMNS = 2048;

// Words one chunk of the chunk-parallel selection publishes: counts by low byte, then the keys above the bucket.
static constant constexpr uint32_t SELECT_CHUNK_WORDS = SELECT_BUCKETS + 1;

static constant constexpr uint32_t PREPARE_DRAFT_BLOCKS_THREADS = 128;

typedef struct {
  uint32_t prefix_tokens;
  // Index cache row of the first committed block.
  uint32_t cached_block_row;
  uint32_t rows_per_group;
  uint32_t blocks_per_group;
  uint32_t candidate_blocks;
  uint32_t blocks_per_query;
  uint32_t max_selectors;
  // Chunks per row of the chunk-parallel selection; 0 selects in the last block groups to score.
  uint32_t select_chunks;
  uint32_t num_splits;
  // Partial rows per split and KV head.
  uint32_t padded_rows;
  uint32_t gate_row_stride;
  // Elements from the start of a QKVG row to its gate.
  uint32_t gate_input_offset;
  uint32_t prepare_tasks;
  uint32_t input_row_stride;
  uint32_t rope_dim;
  float rope_scale;
  uint32_t rope_position_offset;
  uint32_t index_prepare_tasks;
  // Elements from the start of a QKVG row to its indexer heads.
  uint32_t index_input_offset;
  // Byte offsets into the workspace, this one and the next six.
  uint32_t scores_offset;
  uint32_t index_query_codes_offset;
  uint32_t index_query_scales_offset;
  uint32_t partial_values_offset;
  uint32_t partial_maxima_offset;
  uint32_t partial_denominators_offset;
  uint32_t select_chunks_offset;
} SparseLayerParams;
} // namespace uzu::attention
