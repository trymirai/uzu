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

// Prepares image to patchifying, see `metal/kernel/vision/image_preprocess.metal`.
[[Kernel]] [[Public]] func VisionImagePreprocess(
  Ptr<uint8_t, Access.Read> src_pixels,
  uint src_width,
  uint src_height,
  Ptr<uint8_t, Access.ReadWrite> dst_pixels,
  uint dst_width,
  uint dst_height,
  AlphaBackground alpha_background,
  [[Specialize]] PixelLayout src_layout,
  [[Axis("dst_width", "64")]] uint x,
  [[Axis("dst_height", "1")]] uint y,
) {
  let resize_taps_x = resize_taps(x, src_width, dst_width);
  let resize_taps_y = resize_taps(y, src_height, dst_height);

  var pixel = float3(0.0);
  for (uint source_x = resize_taps_x.first; source_x < resize_taps_x.end; ++source_x) {
    var column = float3(0.0);
    for (uint source_y = resize_taps_y.first; source_y < resize_taps_y.end; ++source_y) {
      let pixel_idx = (source_y * src_width + source_x) * pixel_size(src_layout);
      let pixel_ptr = src_pixels + pixel_idx;
      var color = uint3(
        get_channel(pixel_ptr, src_layout, ColorChannel.Red),
        get_channel(pixel_ptr, src_layout, ColorChannel.Green),
        get_channel(pixel_ptr, src_layout, ColorChannel.Blue),
      );
      if (src_layout == PixelLayout.RGBA) {
        let alpha = get_channel(pixel_ptr, src_layout, ColorChannel.Alpha);
        let background = background_alpha(source_x, source_y, alpha_background);
        color = uint3(
          blend_alpha(color.x, alpha, background),
          blend_alpha(color.y, alpha, background),
          blend_alpha(color.z, alpha, background),
        );
      }
      column += float3(color) * resize_weight(resize_taps_y, source_y);
    }
    pixel += column * resize_weight(resize_taps_x, source_x);
  }

  let target_idx = (y * dst_width + x) * ENCODER_IMAGE_CHANNELS;
  dst_pixels[target_idx] = round_channel(pixel.x);
  dst_pixels[target_idx + 1] = round_channel(pixel.y);
  dst_pixels[target_idx + 2] = round_channel(pixel.z);
}
