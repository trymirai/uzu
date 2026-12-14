#pragma once

#include <metal_stdlib>

// Source pixels that one target pixel reads along one axis, and what their CatmullRom weights need.
// Same window and weights as `image::imageops::resize(.., FilterType::CatmullRom)`.
struct ResizeTaps {
  // First source pixel of the window
  uint first;

  // One past the last source pixel: the window is [first, end), clamped to the image
  uint end;

  // Center of the target pixel in source pixel indices (source pixel i is centered at i)
  float center;

  // Filter stretch: the source / target ratio when downscaling, so the filter also smooths against aliasing. 1 when
  // upscaling
  float scale;

  // Sum of the raw weights over the window, to normalize them to 1 also where the image edge clamps the window
  float weight_sum;
};

// CatmullRom cubic (B = 0, C = 0.5), nonzero for |x| < 2
METAL_FUNC float catmull_rom(float x) {
  const float a = metal::abs(x);
  float k = 0.0f;
  if (a < 1.0f) {
    k = 9.0f * (a * a * a) - 15.0f * (a * a) + 6.0f;
  } else if (a < 2.0f) {
    k = -3.0f * (a * a * a) + 15.0f * (a * a) - 24.0f * a + 12.0f;
  }
  return metal::precise::divide(k, 6.0f);
}

// Taps of target pixel `target` when `source_size` pixels are resized to `target_size` along one axis.
// precise::divide keeps divisions IEEE exact like the CPU kernel, fast-math division is approximate.
METAL_FUNC ResizeTaps resize_taps(uint target, uint source_size, uint target_size) {
  const float ratio = metal::precise::divide(float(source_size), float(target_size));
  const float scale = metal::max(ratio, 1.0f);
  const float support = 2.0f * scale;
  const float input = (float(target) + 0.5f) * ratio;

  ResizeTaps taps;
  taps.first = uint(metal::clamp(int(metal::floor(input - support)), 0, int(source_size) - 1));
  taps.end = uint(metal::clamp(int(metal::ceil(input + support)), int(taps.first) + 1, int(source_size)));
  taps.center = input - 0.5f;
  taps.scale = scale;
  taps.weight_sum = 0.0f;
  for (uint source = taps.first; source < taps.end; ++source) {
    taps.weight_sum += catmull_rom(metal::precise::divide(float(source) - taps.center, scale));
  }
  return taps;
}

// Normalized weight of source pixel `source` from the window of `taps`; the weights of a window sum to 1
METAL_FUNC float resize_weight(const thread ResizeTaps& taps, uint source) {
  const float distance = metal::precise::divide(float(source) - taps.center, taps.scale);
  return metal::precise::divide(catmull_rom(distance), taps.weight_sum);
}