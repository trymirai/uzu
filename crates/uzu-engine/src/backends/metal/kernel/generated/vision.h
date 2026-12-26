// Auto-generated from gpu_types/vision - do not edit manually
#pragma once

#include <metal_stdlib>
using namespace metal;

namespace uzu::vision {
// Color channels of a vision encoder input image (RGB)
static constant constexpr uint32_t ENCODER_IMAGE_CHANNELS = 3;

static constant constexpr uint32_t MAX_CHANNEL_VALUE = 255;

typedef struct {
  uint32_t cell_size;
  uint32_t light[3];
  uint32_t dark[3];
} AlphaBackground;

typedef struct {
  uint32_t cells[2];
  float weights[2];
} BilinearTap;

enum class ColorChannel : uint32_t {
  Red = 0,
  Green = 1,
  Blue = 2,
  Alpha = 3,
};

enum class PixelLayout : uint32_t {
  RGB = 0,
  RGBA = 1,
};
} // namespace uzu::vision
