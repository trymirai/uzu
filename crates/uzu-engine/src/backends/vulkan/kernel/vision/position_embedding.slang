import definitions;
import vision.patch_grid;

float vision_linspace(uint index, uint count, uint side) {
  if (count <= 1) return 0.0f;
  let end = float(side - 1);
  let step = end / float(count - 1);
  return index < count / 2 ? float(index) * step : end - float(count - index - 1) * step;
}

float vision_table_coordinate(uint index, uint count, uint side, bool align_corners) {
  if (align_corners) return vision_linspace(index, count, side);
  let center = (float(index) + 0.5f) * float(side) / float(count) - 0.5f;
  return clamp(center, 0.0f, float(side - 1));
}

[[Variants("T", "bf16")]]
[[Kernel]] [[Public]] func VisionPositionEmbedding<T: IStorageFloat>(
  Ptr<T, Access.Read> table,
  Ptr<T, Access.ReadWrite> stream,
  uint side,
  uint grid_width,
  uint grid_height,
  uint merge_size,
  uint model_dim,
  uint length,
  [[Specialize]] bool align_corners,
  [[Axis("length / 4", "256")]] uint output_index,
) {
  // Each thread adds 4 consecutive channels; model_dim must be a multiple of 4
  let first_element = output_index * 4;
  let patch = vision_patch_coordinates(first_element / model_dim, grid_width, merge_size);
  let x = vision_table_coordinate(patch.x, grid_width, side, align_corners);
  let y = vision_table_coordinate(patch.y, grid_height, side, align_corners);
  let x0 = uint(x);
  let y0 = uint(y);
  let x1 = min(x0 + 1, side - 1);
  let y1 = min(y0 + 1, side - 1);
  let dx = x - float(x0);
  let dy = y - float(y0);

  uint4 corners = uint4(y0 * side + x0, y0 * side + x1, y1 * side + x0, y1 * side + x1);
  float4 weights = float4((1 - dy) * (1 - dx), (1 - dy) * dx, dy * (1 - dx), dy * dx);
  let channel = first_element % model_dim;
  // Accumulated in float, rounded to T once when added to the stream
  float4 embedding = float4(0.0f);
  let vector = (model_dim & 3u) == 0u;
  [unroll]
  for (uint i = 0; i < 4; ++i) {
    let offset = corners[i] * model_dim + channel;
    let sample = vector ? load_float4_aligned(table, offset) : load_float4(table, offset);
    embedding += sample * weights[i];
  }
  let current = load_float4_aligned(stream, first_element);
  store_float4_aligned(stream, first_element, current + embedding);
}
