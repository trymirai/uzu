// Auto-generated from gpu_types/sampling - do not edit manually
#pragma once

#include <metal_stdlib>
using namespace metal;

namespace uzu::sampling {
static constant constexpr uint32_t MAX_THREADGROUPS_PER_ROW = 32;

static constant constexpr uint32_t ROW_ARRIVAL_COUNTER_WORDS = 32;

static constant constexpr uint32_t ROW_SYNC_SCRATCH_WORDS = ROW_ARRIVAL_COUNTER_WORDS + 2 * MAX_THREADGROUPS_PER_ROW;
} // namespace uzu::sampling
