import definitions;
import generated.vision;
import vision.color;
import vision.resize;

// SPIR-V `Round` leaves the direction of .5 to the driver; Metal and Rust round it away from zero.
uint8_t round_channel(float value) {
  let clamped = clamp(value, 0.0, MAX_CHANNEL_VALUE);
  let whole = floor(clamped);
  return uint8_t(clamped - whole >= 0.5 ? whole + 1.0 : whole);
}

// Blends an RGB or RGBA image over the alpha background and resizes it with CatmullRom into an RGB image,
// see `metal/kernel/vision/image_preprocess.metal`.
[[Kernel]] [[Public]] func VisionImagePreprocess(
  Ptr<uint8_t, Access.Read> pixels,
  Ptr<uint8_t, Access.ReadWrite> target,
  uint source_width,
  uint source_height,
  uint width,
  uint height,
  PixelLayout pixel_layout,
  AlphaBackground alpha_background,
  [[Axis("width", "64")]] uint x,
  [[Axis("height", "1")]] uint y,
) {
  let taps_x = resize_taps(x, source_width, width);
  let taps_y = resize_taps(y, source_height, height);
  var value = float3(0.0);
  for (uint source_x = taps_x.first; source_x < taps_x.end; ++source_x) {
    var column = float3(0.0);
    for (uint source_y = taps_y.first; source_y < taps_y.end; ++source_y) {
      let pixel_idx = (source_y * source_width + source_x) * pixel_size(pixel_layout);
      let pixel = pixels + pixel_idx;
      let alpha = get_channel(pixel, pixel_layout, ColorChannel.Alpha);
      let background = background_alpha(source_x, source_y, alpha_background);
      let r = get_channel(pixel, pixel_layout, ColorChannel.Red);
      let g = get_channel(pixel, pixel_layout, ColorChannel.Green);
      let b = get_channel(pixel, pixel_layout, ColorChannel.Blue);
      let r_bl = blend_alpha(r, alpha, background);
      let g_bl = blend_alpha(g, alpha, background);
      let b_bl = blend_alpha(b, alpha, background);
      let blended = float3(float(r_bl), float(g_bl), float(b_bl));
      column += blended * resize_weight(taps_y, source_y);
    }
    value += column * resize_weight(taps_x, source_x);
  }

  let target_idx = (y * width + x) * CHANNELS;
  target[target_idx] = round_channel(value.x);
  target[target_idx + 1] = round_channel(value.y);
  target[target_idx + 2] = round_channel(value.z);
}
