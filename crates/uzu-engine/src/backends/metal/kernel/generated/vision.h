// Auto-generated from gpu_types/vision - do not edit manually
#pragma once

#include <metal_stdlib>
using namespace metal;

namespace uzu::vision {
// Color channels of a vision encoder input image (RGB)
static constant constexpr uint32_t CHANNELS = 3;

static constant constexpr uint32_t SOURCE_CHANNELS = 4;

static constant constexpr float MAX_CHANNEL_VALUE = 255.0;

typedef struct {
  uint32_t cell_size;
  uint32_t light;
  uint32_t dark;
} AlphaBackground;

enum class PixelLayout : uint32_t {
  RGBA = 0,
};
} // namespace uzu::vision
