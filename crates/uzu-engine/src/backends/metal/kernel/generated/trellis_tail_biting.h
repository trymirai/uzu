// Auto-generated from gpu_types/trellis_tail_biting - do not edit manually
#pragma once

#include <metal_stdlib>
using namespace metal;

namespace uzu::trellis_tail_biting {
typedef struct {
  float center;
  float code_scale;
} TailBitingParams;

static constant constexpr uint32_t HASH[4] = {580651191, 388088577, 482245041, 4019453421};

static constant constexpr uint32_t NIBBLES[4] = {2763038931, 1453558779, 1740407341, 3983819811};

static constant constexpr uint32_t SECOND[4] = {3391488409, 3768826599, 810818725, 1734650423};
} // namespace uzu::trellis_tail_biting
