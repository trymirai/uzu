#include <metal_stdlib>
#include "../common/dsl.h"
#include "../generated/vision.h"
#include "color.h"

using namespace uzu::vision;

// Threads of a threadgroup: it makes this many target pixels of one row and sums this many source columns at a time
#define VISION_IMAGE_PREPROCESS_THREADS 256

// Source pixel (source_x, source_y) blended over the alpha background: its light color when solid_background, else its
// checkerboard
METAL_FUNC float3 source_color(
    const device uchar* src_pixels,
    uint src_width,
    uint source_x,
    uint source_y,
    PixelLayout src_layout,
    bool solid_background,
    const constant AlphaBackground& alpha_background
) {
  const device uchar* pixel_ptr = src_pixels + (source_y * src_width + source_x) * pixel_size(src_layout);
  uchar3 color = uchar3(
      get_channel(pixel_ptr, src_layout, ColorChannel::Red),
      get_channel(pixel_ptr, src_layout, ColorChannel::Green),
      get_channel(pixel_ptr, src_layout, ColorChannel::Blue)
  );
  if (src_layout == PixelLayout::RGBA) {
    const uchar alpha = get_channel(pixel_ptr, src_layout, ColorChannel::Alpha);
    const constant uint* light = alpha_background.light;
    const uchar3 background = solid_background ? uchar3(light[0], light[1], light[2])
                                               : background_alpha(source_x, source_y, alpha_background);
    color = blend_alpha(color, alpha, background);
  }
  return float3(color);
}

// Prepares image to patchifying:
// * blends an image over the alpha background
// * resizes it into an RGB image with the filter weights of `ResizeTable`: vertical sums first, then horizontal,
//   rounded to 8 bits once
//
// A threadgroup makes VISION_IMAGE_PREPROCESS_THREADS target pixels of one row. Its threads first sum the source
// columns these pixels read vertically, one column per thread, then after a barrier each thread sums its own window
// of them horizontally. So a source pixel is read once per target row, not once per target pixel. When the pixels
// read more columns than there are threads, the columns go in chunks.
//
// @param src_pixels         — source image [src_height, src_width, pixel_size(src_layout)], straight alpha
// @param src_width          — source image width
// @param src_height         — source image height
// @param dst_pixels         — result image [dst_height, dst_width, ENCODER_IMAGE_CHANNELS]
// @param dst_width          — result image width
// @param dst_height         — result image height
// @param alpha_background   — checkerboard behind transparent pixels: cells of cell_size source pixels, RGB color light
//                             in the top-left cell, dark in its neighbors; cell_size = 0 is a solid light background
// @param x_windows          — [dst_width, 2] first and end source column of the window of each target column
// @param x_weights          — [dst_width, x_window_capacity] normalized weights of each window, from its first column
// @param x_window_capacity  — length of the longest window along x
// @param y_windows, y_weights, y_window_capacity — the same for rows
// @param src_layout         — source image layout of pixels
// @param solid_background   — alpha_background.cell_size == 0: every transparent pixel is blended over its light
//                             color, with no per-pixel checkerboard lookup
// @param column_sums        — vertical sums of one chunk of source columns
// @param strip, y           — VISION_IMAGE_PREPROCESS_THREADS target pixels of row y, one threadgroup each
// @param lane               — thread of the threadgroup: one column sum per chunk, then one target pixel
PUBLIC KERNEL(VisionImagePreprocess)(
    const device uchar* src_pixels,
    constant uint& src_width,
    constant uint& src_height,
    device uchar* dst_pixels,
    constant uint& dst_width,
    constant uint& dst_height,
    const constant AlphaBackground& alpha_background,
    const device uint* x_windows,
    const device float* x_weights,
    constant uint& x_window_capacity,
    const device uint* y_windows,
    const device float* y_weights,
    constant uint& y_window_capacity,
    const PixelLayout src_layout SPECIALIZE,
    const bool solid_background SPECIALIZE,
    threadgroup float3 column_sums[VISION_IMAGE_PREPROCESS_THREADS],
    const uint strip GROUPS(dst_width.div_ceil(VISION_IMAGE_PREPROCESS_THREADS)),
    const uint y GROUPS(dst_height),
    const uint lane THREADS(VISION_IMAGE_PREPROCESS_THREADS)
) {
  const uint strip_first = strip * VISION_IMAGE_PREPROCESS_THREADS;
  const uint strip_last = metal::min(strip_first + VISION_IMAGE_PREPROCESS_THREADS, dst_width) - 1;
  const uint columns_end = x_windows[2 * strip_last + 1];

  const uint first_y = y_windows[2 * y];
  const uint end_y = y_windows[2 * y + 1];
  const device float* weights_y = y_weights + y * y_window_capacity;

  // Threads past the right edge make no pixel: their window is empty
  const uint x = strip_first + lane;
  const uint first_x = x < dst_width ? x_windows[2 * x] : 0;
  const uint end_x = x < dst_width ? x_windows[2 * x + 1] : 0;
  const device float* weights_x = x_weights + x * x_window_capacity;

  float3 pixel = float3(0.0f);
  for (uint chunk_first = x_windows[2 * strip_first]; chunk_first < columns_end;
       chunk_first += VISION_IMAGE_PREPROCESS_THREADS) {
    const uint column_x = chunk_first + lane;
    if (column_x < columns_end) {
      float3 column = float3(0.0f);
      for (uint source_y = first_y; source_y < end_y; ++source_y) {
        column +=
            source_color(src_pixels, src_width, column_x, source_y, src_layout, solid_background, alpha_background) *
            weights_y[source_y - first_y];
      }
      column_sums[lane] = column;
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);

    const uint chunk_end = chunk_first + VISION_IMAGE_PREPROCESS_THREADS;
    for (uint source_x = metal::max(first_x, chunk_first); source_x < metal::min(end_x, chunk_end); ++source_x) {
      pixel += column_sums[source_x - chunk_first] * weights_x[source_x - first_x];
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  }

  if (x < dst_width) {
    const uchar3 rgb = uchar3(metal::round(metal::clamp(pixel, float3(0.0f), float3(MAX_CHANNEL_VALUE))));
    const uint target_idx = (y * dst_width + x) * ENCODER_IMAGE_CHANNELS;
    dst_pixels[target_idx] = rgb.r;
    dst_pixels[target_idx + 1] = rgb.g;
    dst_pixels[target_idx + 2] = rgb.b;
  }
}
