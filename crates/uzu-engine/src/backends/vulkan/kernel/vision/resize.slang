// Source pixels that one target pixel reads along one axis, and what their CatmullRom weights need.
// Same window and weights as `image::imageops::resize(.., FilterType::CatmullRom)`.
public struct ResizeTaps {
  // First source pixel of the window
  public uint first;

  // One past the last source pixel: the window is [first, end), clamped to the image
  public uint end;

  // Center of the target pixel in source pixel indices (source pixel i is centered at i)
  public float center;

  // Filter stretch: the source / target ratio when downscaling, so the filter also smooths against aliasing. 1 when upscaling
  public float scale;

  // Sum of the raw weights over the window, to normalize them to 1 also where the image edge clamps the window
  public float weight_sum;
};

// CatmullRom cubic (B = 0, C = 0.5), nonzero for |x| < 2
float catmull_rom(float x) {
  let a = abs(x);
  var k = 0.0;
  if (a < 1.0) {
    k = 9.0 * (a * a * a) - 15.0 * (a * a) + 6.0;
  } else if (a < 2.0) {
    k = -3.0 * (a * a * a) + 15.0 * (a * a) - 24.0 * a + 12.0;
  }
  return k / 6.0;
}

// Taps of target pixel `target` when `source_size` pixels are resized to `target_size` along one axis.
public ResizeTaps resize_taps(uint target, uint source_size, uint target_size) {
  let ratio = float(source_size) / float(target_size);
  let scale = max(ratio, 1.0);
  let support = 2.0 * scale;
  let input = (float(target) + 0.5) * ratio;

  ResizeTaps taps;
  taps.first = uint(clamp(int(floor(input - support)), 0, int(source_size) - 1));
  taps.end = uint(clamp(int(ceil(input + support)), int(taps.first) + 1, int(source_size)));
  taps.center = input - 0.5;
  taps.scale = scale;
  taps.weight_sum = 0.0;
  for (uint source = taps.first; source < taps.end; ++source) {
    taps.weight_sum += catmull_rom((float(source) - taps.center) / scale);
  }
  return taps;
}

// Normalized weight of source pixel `source` from the window of `taps`; the weights of a window sum to 1
public float resize_weight(ResizeTaps taps, uint source) {
  return catmull_rom((float(source) - taps.center) / taps.scale) / taps.weight_sum;
}
