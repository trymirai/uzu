#include <metal_stdlib>
#include "../common/dsl.h"
#include "../generated/vision.h"
#include "patch_grid.h"

using namespace uzu::vision;

// Convert RGB image into patch embedding input.
// A patch is [channel, frame, y, x], and every frame repeats the image.
//
// Example: image 4x4, 1 channel, patch 2x2:
//
// image (pixels)                  in-memory pixels (row by row):
//   a  b │ c  d                   a b c d e f g h i j k l m n o p
//   e  f │ g  h
//  ──────┼──────
//   i  j │ k  l
//   m  n │ o  p
//
// 1. image splits in 4 patches 2x2:
//  row 0 (left top):        a b e f
//  row 1 (right top):       c d g h
//  row 2 (left bottom):     i j m n
//  row 3 (right bottom):    k l o p
//
// 2. 3 channels:
//    in pixels:            aR aG aB bR bG bB …
//    in patch row 0:       aR bR eR fR │ aG bG eG fG │ aB bB eB fB
//
// 3. 2 frames:
//    row 0:  aR bR eR fR aR bR eR fR │ aG … aG … │ aB … aB …
//            └─ frame0 ─┘└─ frame1 ─┘
//
// @param src_pixels            — input image [src_height, src_width, ENCODER_IMAGE_CHANNELS]
// @param src_width             — image width
// @param src_height            — image height
// @param patches               — result patches
//                                [rows, ENCODER_IMAGE_CHANNELS * temporal_patch_size * patch_size * patch_size]
// @param rows                  — number of patch rows; grid is [patch_size * patch_size, rows],
//                                one thread per pixel writes all channels and frames
// @param image_mean            — mean for image normalization [ENCODER_IMAGE_CHANNELS], each value for each channel
// @param image_std             — std dev for image normalization [ENCODER_IMAGE_CHANNELS],
//                                each value for each channel
// @param patch_size            — patch side size
// @param merge_size            — block side size for merger (how many patches merge in 1 token)
// @param temporal_patch_size   — frames count per patch
// @param pad_pixels            — the grid covers the image rounded up to whole merge blocks, and pixels outside the
//                                image are -1 on the 0-255 scale, before rescaling and normalization
template <typename T>
VARIANTS(T, bfloat)
PUBLIC KERNEL(VisionPatchify)(
    const device uchar* src_pixels,
    constant uint& src_width,
    constant uint& src_height,
    device T* patches,
    constant uint& rows,
    const device float* image_mean,
    const device float* image_std,
    constant uint& patch_size,
    constant uint& merge_size,
    constant uint& temporal_patch_size,
    const bool pad_pixels SPECIALIZE,
    const uint channel_col AXIS(patch_size * patch_size, 256),
    const uint patch_row AXIS(rows, 1)
) {
  static_assert(ENCODER_IMAGE_CHANNELS == 3, "pixels are read as float3");
  const uint patch_area = patch_size * patch_size;
  const uint channel_dim = temporal_patch_size * patch_area;
  const uint patch_dim = ENCODER_IMAGE_CHANNELS * channel_dim;

  const uint y_in_patch = channel_col / patch_size;
  const uint x_in_patch = channel_col % patch_size;

  const uint block_size = patch_size * merge_size;
  const uint grid_width = pad_pixels ? (src_width + block_size - 1) / block_size * merge_size : src_width / patch_size;
  const uint2 patch_position = vision_patch_coordinates(patch_row, grid_width, merge_size);
  const uint y = patch_position.y * patch_size + y_in_patch;
  const uint x = patch_position.x * patch_size + x_in_patch;

  float3 pixel = float3(-1.0f);
  if (!pad_pixels || (x < src_width && y < src_height)) {
    const uint pixel_idx = (y * src_width + x) * ENCODER_IMAGE_CHANNELS;
    pixel = float3(src_pixels[pixel_idx], src_pixels[pixel_idx + 1], src_pixels[pixel_idx + 2]);
  }

  for (uint channel = 0; channel < ENCODER_IMAGE_CHANNELS; ++channel) {
    const float rescaled_pixel = pixel[channel] / MAX_CHANNEL_VALUE;
    const float normalized_pixel = (rescaled_pixel - image_mean[channel]) / image_std[channel];
    const uint patch_idx = patch_row * patch_dim + channel * channel_dim + channel_col;
    const T value = static_cast<T>(normalized_pixel);
    for (uint frame = 0; frame < temporal_patch_size; ++frame) {
      patches[patch_idx + frame * patch_area] = value;
    }
  }
}
