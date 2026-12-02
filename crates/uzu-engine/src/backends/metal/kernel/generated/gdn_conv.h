// Auto-generated from gpu_types/gdn_conv - do not edit manually
#pragma once

#include <metal_stdlib>
using namespace metal;

namespace uzu::gdn_conv {
static constant constexpr uint32_t CONV_KERNEL_SIZE = 4;

static constant constexpr uint32_t CONV_STATE_TAPS = CONV_KERNEL_SIZE - 1;
} // namespace uzu::gdn_conv
