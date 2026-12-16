import definitions;
import generated.vision;
import vision.patch_grid;

[[Variants("T", "bf16")]]
[[Kernel]] [[Public]] func VisionPatchify<T: IStorageFloat>(
  Ptr<uint8_t, Access.Read> src_pixels,
  uint src_width,
  uint src_height,
  Ptr<T, Access.ReadWrite> patches,
  uint patches_length,
  Ptr<float, Access.Read> image_mean,
  Ptr<float, Access.Read> image_std,
  uint patch_size,
  uint merge_size,
  uint temporal_patch_size,
  [[Specialize]] bool pad_pixels,
  [[Axis("3 * temporal_patch_size * patch_size * patch_size", "64")]] uint col,
  [[Axis("patches_length / (3 * temporal_patch_size * patch_size * patch_size)", "4")]] uint patch_row,
) {
  static_assert(ENCODER_IMAGE_CHANNELS == 3, "ENCODER_IMAGE_CHANNELS must match the dispatch expression");
  let patch_area = patch_size * patch_size;
  let channel_stride = temporal_patch_size * patch_area;
  let patch_dim = ENCODER_IMAGE_CHANNELS * channel_stride;
  let block_size = patch_size * merge_size;
  let grid_width = pad_pixels ? (src_width + block_size - 1) / block_size * merge_size : src_width / patch_size;
  let patch = vision_patch_coordinates(patch_row, grid_width, merge_size);
  let channel = col / channel_stride;
  // Temporal frames of a still image all read the same spatial patch.
  let y = patch.y * patch_size + (col % patch_area) / patch_size;
  let x = patch.x * patch_size + col % patch_size;
  float pixel = -1.0;
  if (!pad_pixels || (x < src_width && y < src_height)) {
    pixel = float(src_pixels[(y * src_width + x) * ENCODER_IMAGE_CHANNELS + channel]);
  }
  let rescaled_pixel = pixel / MAX_CHANNEL_VALUE;
  patches[patch_row * patch_dim + col] = T.fromFloat((rescaled_pixel - image_mean[channel]) / image_std[channel]);
}
