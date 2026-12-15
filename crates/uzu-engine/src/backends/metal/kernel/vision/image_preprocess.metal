#include <metal_stdlib>
#include "../common/dsl.h"
#include "../generated/vision.h"
#include "color.h"
#include "resize.h"

using namespace uzu::vision;

// Prepares image to patchifying:
// * blends an image over the alpha background
// * resizes it with CatmullRom into an RGB image: vertical sums first, then horizontal, rounded to 8 bits once
//
// @param src_pixels        — source image [src_height, src_width, pixel_size(src_layout)], straight alpha
// @param src_width         — source image width
// @param src_height        — source image height
// @param dst_pixels        — result image [dst_height, dst_width, ENCODER_IMAGE_CHANNELS]
// @param dst_width         — result image width
// @param dst_height        — result image height
// @param alpha_background  — checkerboard behind transparent pixels: cells of cell_size source pixels, light in the
//                            top-left cell, dark in the others; cell_size = 0 is a solid light background
// @param src_layout        — source image layout of pixels
// @param x, y              — target pixel, one thread per pixel
PUBLIC KERNEL(VisionImagePreprocess)(
    const device uchar* src_pixels,
    constant uint& src_width,
    constant uint& src_height,
    device uchar* dst_pixels,
    constant uint& dst_width,
    constant uint& dst_height,
    const constant AlphaBackground& alpha_background,
    const PixelLayout src_layout SPECIALIZE,
    const uint x AXIS(dst_width, 64),
    const uint y AXIS(dst_height, 1)
) {
  const ResizeTaps resize_taps_x = resize_taps(x, src_width, dst_width);
  const ResizeTaps resize_taps_y = resize_taps(y, src_height, dst_height);

  float3 pixel = float3(0.0f);
  for (uint source_x = resize_taps_x.first; source_x < resize_taps_x.end; ++source_x) {
    float3 column = float3(0.0f);
    for (uint source_y = resize_taps_y.first; source_y < resize_taps_y.end; ++source_y) {
      const uint pixel_idx = (source_y * src_width + source_x) * pixel_size(src_layout);
      const device uchar* pixel_ptr = src_pixels + pixel_idx;
      uint3 color = uint3(
          get_channel(pixel_ptr, src_layout, ColorChannel::Red),
          get_channel(pixel_ptr, src_layout, ColorChannel::Green),
          get_channel(pixel_ptr, src_layout, ColorChannel::Blue)
      );
      if (src_layout == PixelLayout::RGBA) {
        const uint alpha = get_channel(pixel_ptr, src_layout, ColorChannel::Alpha);
        const uint background = background_alpha(source_x, source_y, alpha_background);
        color = uint3(
            blend_alpha(color.r, alpha, background),
            blend_alpha(color.g, alpha, background),
            blend_alpha(color.b, alpha, background)
        );
      }
      column += float3(color) * resize_weight(resize_taps_y, source_y);
    }
    pixel += column * resize_weight(resize_taps_x, source_x);
  }

  const uchar3 rgb = uchar3(metal::round(metal::clamp(pixel, float3(0.0f), float3(MAX_CHANNEL_VALUE))));
  const uint target_idx = (y * dst_width + x) * ENCODER_IMAGE_CHANNELS;
  dst_pixels[target_idx] = rgb.r;
  dst_pixels[target_idx + 1] = rgb.g;
  dst_pixels[target_idx + 2] = rgb.b;
}
