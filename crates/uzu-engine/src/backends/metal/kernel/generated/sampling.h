// Auto-generated from gpu_types/sampling - do not edit manually
#pragma once

#include <metal_stdlib>
using namespace metal;

namespace uzu::sampling {
static constant constexpr uint32_t THREADGROUPS_PER_SPLIT_ROW = 4;

static constant constexpr uint32_t ROW_ARRIVAL_COUNTER_WORDS = 32;

static constant constexpr uint32_t ROW_PARTIALS_WORDS = 64;

static constant constexpr uint32_t ROW_SYNC_SCRATCH_WORDS = ROW_ARRIVAL_COUNTER_WORDS + 2 * ROW_PARTIALS_WORDS;
} // namespace uzu::sampling
