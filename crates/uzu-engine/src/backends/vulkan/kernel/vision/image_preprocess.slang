import definitions;
import generated.vision;
import vision.color;

// SPIR-V `Round` leaves the direction of .5 to the driver; Metal and Rust round it away from zero.
uint8_t round_channel(float value) {
  let clamped = clamp(value, 0.0, MAX_CHANNEL_VALUE);
  let whole = floor(clamped);
  return uint8_t(clamped - whole >= 0.5 ? whole + 1.0 : whole);
}

// Prepares image to patchifying, see `metal/kernel/vision/image_preprocess.metal`. One thread per target pixel.
[[Kernel]] [[Public]] func VisionImagePreprocess(
  Ptr<uint8_t, Access.Read> src_pixels,
  uint src_width,
  uint src_height,
  Ptr<uint8_t, Access.ReadWrite> dst_pixels,
  uint dst_width,
  uint dst_height,
  AlphaBackground alpha_background,
  Ptr<uint, Access.Read> x_windows,
  Ptr<float, Access.Read> x_weights,
  uint x_window_capacity,
  Ptr<uint, Access.Read> y_windows,
  Ptr<float, Access.Read> y_weights,
  uint y_window_capacity,
  [[Specialize]] PixelLayout src_layout,
  [[Specialize]] bool solid_background,
  [[Axis("dst_width", "64")]] uint x,
  [[Axis("dst_height", "1")]] uint y,
) {
  let first_x = x_windows[2 * x];
  let end_x = x_windows[2 * x + 1];
  let first_y = y_windows[2 * y];
  let end_y = y_windows[2 * y + 1];

  var pixel = float3(0.0);
  for (uint source_x = first_x; source_x < end_x; ++source_x) {
    var column = float3(0.0);
    for (uint source_y = first_y; source_y < end_y; ++source_y) {
      let pixel_idx = (source_y * src_width + source_x) * pixel_size(src_layout);
      let pixel_ptr = src_pixels + pixel_idx;
      var color = uint8_t3(
        get_channel(pixel_ptr, src_layout, ColorChannel.Red),
        get_channel(pixel_ptr, src_layout, ColorChannel.Green),
        get_channel(pixel_ptr, src_layout, ColorChannel.Blue),
      );
      if (src_layout == PixelLayout.RGBA) {
        let alpha = get_channel(pixel_ptr, src_layout, ColorChannel.Alpha);
        let light = alpha_background.light;
        let background = solid_background ? uint8_t3(uint3(light[0], light[1], light[2]))
                                          : background_alpha(source_x, source_y, alpha_background);
        color = blend_alpha(color, alpha, background);
      }
      column += float3(color) * y_weights[y * y_window_capacity + source_y - first_y];
    }
    pixel += column * x_weights[x * x_window_capacity + source_x - first_x];
  }

  let target_idx = (y * dst_width + x) * ENCODER_IMAGE_CHANNELS;
  dst_pixels[target_idx] = round_channel(pixel.x);
  dst_pixels[target_idx + 1] = round_channel(pixel.y);
  dst_pixels[target_idx + 2] = round_channel(pixel.z);
}
