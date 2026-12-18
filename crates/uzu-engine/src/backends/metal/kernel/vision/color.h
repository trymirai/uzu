#pragma once

#include <metal_stdlib>
#include "../generated/vision.h"

METAL_FUNC uint pixel_size(uzu::vision::PixelLayout pixel_layout) {
  switch (pixel_layout) {
  case uzu::vision::PixelLayout::RGB:
    return 3;
  case uzu::vision::PixelLayout::RGBA:
    return 4;
  }
}

METAL_FUNC uchar
get_channel(const device uchar* pixels, uzu::vision::PixelLayout pixel_layout, uzu::vision::ColorChannel channel) {
  switch (pixel_layout) {
  case uzu::vision::PixelLayout::RGB:
    switch (channel) {
    case uzu::vision::ColorChannel::Red:
      return pixels[0];
    case uzu::vision::ColorChannel::Green:
      return pixels[1];
    case uzu::vision::ColorChannel::Blue:
      return pixels[2];
    case uzu::vision::ColorChannel::Alpha:
      return uzu::vision::MAX_CHANNEL_VALUE;
    }
  case uzu::vision::PixelLayout::RGBA:
    switch (channel) {
    case uzu::vision::ColorChannel::Red:
      return pixels[0];
    case uzu::vision::ColorChannel::Green:
      return pixels[1];
    case uzu::vision::ColorChannel::Blue:
      return pixels[2];
    case uzu::vision::ColorChannel::Alpha:
      return pixels[3];
    }
  }
}

METAL_FUNC uchar3 background_alpha(uint x, uint y, const constant uzu::vision::AlphaBackground& alpha_background) {
  const uint cell_size = alpha_background.cell_size;
  const bool is_light = cell_size == 0 || (x / cell_size + y / cell_size) % 2 == 0;
  const constant uint* color = is_light ? alpha_background.light : alpha_background.dark;
  return uchar3(color[0], color[1], color[2]);
}

METAL_FUNC uchar3 blend_alpha(uchar3 color, uchar alpha, uchar3 background) {
  // The products don't fit into 8 bits
  const uint3 weighted = uint3(color) * alpha + uint3(background) * (uzu::vision::MAX_CHANNEL_VALUE - alpha);
  return uchar3((weighted + uzu::vision::MAX_CHANNEL_VALUE / 2) / uzu::vision::MAX_CHANNEL_VALUE);
}
