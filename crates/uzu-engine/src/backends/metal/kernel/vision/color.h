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

METAL_FUNC uint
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

METAL_FUNC uint background_alpha(uint x, uint y, const constant uzu::vision::AlphaBackground& alpha_background) {
  const uint cell_size = alpha_background.cell_size;
  return cell_size == 0 || (x / cell_size + y / cell_size) % 2 == 0 ? alpha_background.light : alpha_background.dark;
}

METAL_FUNC uint blend_alpha(uint color, uint alpha, uint background) {
  return (color * alpha + background * (uzu::vision::MAX_CHANNEL_VALUE - alpha) + uzu::vision::MAX_CHANNEL_VALUE / 2) /
         uzu::vision::MAX_CHANNEL_VALUE;
}
