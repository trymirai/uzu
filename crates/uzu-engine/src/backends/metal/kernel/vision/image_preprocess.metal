#include <metal_stdlib>
#include "../common/dsl.h"
#include "../generated/vision.h"
#include "color.h"
#include "resize.h"

using namespace uzu::vision;

// Blends an RGB or RGBA image over the alpha background and resizes it with CatmullRom into an RGB image, the same as
// `image::imageops::resize(.., FilterType::CatmullRom)` of the blended image: vertical sums first, then horizontal,
// rounded to 8 bits once. The background is drawn in source pixels, so the checkerboard is exact at any scale.
//
// @param pixels            — source image [source_height, source_width, pixel_size(pixel_layout)], straight alpha
// @param target            — result image [height, width, CHANNELS]
// @param source_width      — source image width
// @param source_height     — source image height
// @param width             — target width
// @param height            — target height
// @param pixel_layout      — channel layout of `pixels`
// @param alpha_background  — checkerboard behind transparent pixels: cells of cell_size source pixels, light in the
//                            top-left cell, dark in the others; cell_size = 0 is a solid light background
// @param x, y              — target pixel, one thread per pixel
PUBLIC KERNEL(VisionImagePreprocess)(
    const device uchar* pixels,
    device uchar* target,
    constant uint& source_width,
    constant uint& source_height,
    constant uint& width,
    constant uint& height,
    const constant PixelLayout& pixel_layout,
    const constant AlphaBackground& alpha_background,
    const uint x AXIS(width, 64),
    const uint y AXIS(height, 1)
) {
  const ResizeTaps taps_x = resize_taps(x, source_width, width);
  const ResizeTaps taps_y = resize_taps(y, source_height, height);
  float3 value = float3(0.0f);
  for (uint source_x = taps_x.first; source_x < taps_x.end; ++source_x) {
    float3 column = float3(0.0f);
    for (uint source_y = taps_y.first; source_y < taps_y.end; ++source_y) {
      const uint pixel_idx = (source_y * source_width + source_x) * pixel_size(pixel_layout);
      const device uchar* pixel = pixels + pixel_idx;
      const uint alpha = get_channel(pixel, pixel_layout, ColorChannel::Alpha);
      const uint background = background_alpha(source_x, source_y, alpha_background);
      const uint r = get_channel(pixel, pixel_layout, ColorChannel::Red);
      const uint g = get_channel(pixel, pixel_layout, ColorChannel::Green);
      const uint b = get_channel(pixel, pixel_layout, ColorChannel::Blue);
      const uint r_bl = blend_alpha(r, alpha, background);
      const uint g_bl = blend_alpha(g, alpha, background);
      const uint b_bl = blend_alpha(b, alpha, background);
      const float3 blended = float3(static_cast<float>(r_bl), static_cast<float>(g_bl), static_cast<float>(b_bl));
      column += blended * resize_weight(taps_y, source_y);
    }
    value += column * resize_weight(taps_x, source_x);
  }

  const uchar3 rgb = uchar3(metal::round(metal::clamp(value, float3(0.0f), float3(MAX_CHANNEL_VALUE))));
  const uint target_idx = (y * width + x) * CHANNELS;
  target[target_idx] = rgb.r;
  target[target_idx + 1] = rgb.g;
  target[target_idx + 2] = rgb.b;
}
