// Auto-generated from gpu_types/vision - do not edit manually
#pragma once

#include <metal_stdlib>
using namespace metal;

namespace uzu::vision {
// Color channels of a vision encoder input image (RGB)
static constant constexpr uint32_t CHANNELS = 3;

// Maximum value of an 8-bit color channel
static constant constexpr float MAX_CHANNEL_VALUE = 255.0;
} // namespace uzu::vision
