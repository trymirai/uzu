// Auto-generated from gpu_types/confidence_head - do not edit manually
#pragma once

#include <metal_stdlib>
using namespace metal;

namespace uzu::confidence_head {
static constant constexpr uint32_t MODEL_MAX = 64;

static constant constexpr uint32_t POOL_HIDDEN_MAX = 16;

static constant constexpr uint32_t EDGE_HIDDEN_MAX = 128;

static constant constexpr uint32_t CHILDREN_MAX = 4;

static constant constexpr uint32_t SLOT_NUMBERS = 4;

static constant constexpr uint32_t POOL_FEATURES = 3;

static constant constexpr uint32_t POOL_INPUTS = 3;

static constant constexpr uint32_t RELATIONS = 6;

static constant constexpr uint32_t TREE_ROWS_MAX = 1024;

typedef struct {
  uint32_t candidates;
  uint32_t children;
  uint32_t tree_slot_count;
  uint32_t vocab_size;
  float logit_cap;
  float epsilon;
} ConfidenceHeadParams;

typedef struct {
  uint32_t candidates;
  uint32_t children;
  uint32_t tree_slot_count;
  uint32_t vocab_size;
  float logit_cap;
  float epsilon;
  float noise_scale;
  uint32_t children_from_pool;
  uint32_t next_rows;
  uint32_t next_start_slot;
  uint32_t ancestor_stride;
  uint32_t lookahead_count;
  uint32_t candidate_depth_count;
  uint32_t probe;
} ConfidenceHeadRoundParams;

enum class ConfidenceHeadRoundWeight : uint32_t {
  PoolEntryWeights = 0,
  PoolEntryBiases = 1,
  PoolHiddenWeights = 2,
  PoolHiddenBiases = 3,
  PoolOutWeights = 4,
  PoolOutBiases = 5,
  SlotStats = 6,
  InputNorm = 7,
  EntryWeights = 8,
  EntryBiases = 9,
  BlockNorm = 10,
  UpWeights = 11,
  UpBiases = 12,
  DownWeights = 13,
  DownBiases = 14,
  FinalNorm = 15,
  ReadoutWeights = 16,
  ReadoutBiases = 17,
};

static constant constexpr uint32_t ROUND_WEIGHT_ALIGN = 8;
} // namespace uzu::confidence_head
