import definitions;
import generated.vision;
import vision.patch_grid;

[[Variants("T", "bf16")]]
[[Kernel]] [[Public]] func VisionPatchify<T: IStorageFloat>(
  Ptr<uint8_t, Access.Read> pixels,
  Ptr<T, Access.ReadWrite> patches,
  Ptr<float, Access.Read> image_mean,
  Ptr<float, Access.Read> image_std,
  uint width,
  uint patch_size,
  uint merge_size,
  uint temporal_patch_size,
  uint length,
  [[Axis("3 * temporal_patch_size * patch_size * patch_size", "64")]] uint col,
  [[Axis("length / (3 * temporal_patch_size * patch_size * patch_size)", "4")]] uint patch_row,
) {
  static_assert(ENCODER_IMAGE_CHANNELS == 3, "ENCODER_IMAGE_CHANNELS must match the dispatch expression");
  let patch_area = patch_size * patch_size;
  let channel_stride = temporal_patch_size * patch_area;
  let patch_dim = ENCODER_IMAGE_CHANNELS * channel_stride;
  let patch = vision_patch_coordinates(patch_row, width / patch_size, merge_size);
  let channel = col / channel_stride;
  // Temporal frames of a still image all read the same spatial patch.
  let y = patch.y * patch_size + (col % patch_area) / patch_size;
  let x = patch.x * patch_size + col % patch_size;
  let pixel = float(pixels[(y * width + x) * ENCODER_IMAGE_CHANNELS + channel]) / MAX_CHANNEL_VALUE;
  patches[patch_row * patch_dim + col] = T.fromFloat((pixel - image_mean[channel]) / image_std[channel]);
}
