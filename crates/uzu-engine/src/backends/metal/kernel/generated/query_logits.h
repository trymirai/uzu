// Auto-generated from gpu_types/query_logits - do not edit manually
#pragma once

#include <metal_stdlib>
using namespace metal;

namespace uzu::query_logits {
typedef struct {
  uint32_t position_offset;
  float alpha;
  uint32_t position_floor;
} LogScalingParams;

typedef struct {
  uint32_t extent;
  float clip_threshold;
  float clip_epsilon;
} RelativeBiasParams;
} // namespace uzu::query_logits
