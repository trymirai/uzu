// Auto-generated from gpu_types/trellis_open - do not edit manually
#pragma once

#include <metal_stdlib>
using namespace metal;

namespace uzu::trellis_open {
static constant constexpr uint32_t COLUMN_GROUP_COUNT = 4;

static constant constexpr uint32_t MAX_DIMENSION = 20480;

static constant constexpr uint32_t MIN_HADAMARD_SIZE = 512;

static constant constexpr uint32_t MAX_HADAMARD_SIZE = 4096;

typedef struct {
  float scale;
  float offsets[4];
} OpenTrellisCodebook;
} // namespace uzu::trellis_open
