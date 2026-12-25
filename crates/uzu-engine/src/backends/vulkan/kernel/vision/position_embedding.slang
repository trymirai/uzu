import definitions;
import vision.patch_grid;

float vision_linspace(uint index, uint count, uint side) {
  if (count <= 1)
    return 0.0f;
  let end = float(side - 1);
  let step = end / float(count - 1);
  return index < count / 2 ? float(index) * step : end - float(count - index - 1) * step;
}

float vision_table_coordinate(uint index, uint count, uint side, bool align_corners, bool zero_padding) {
  if (align_corners)
    return vision_linspace(index, count, side);
  let center = (float(index) + 0.5f) * float(side) / float(count) - 0.5f;
  return zero_padding ? center : clamp(center, 0.0f, float(side - 1));
}

// Weights of the table cells `cell` and `cell + 1` around `coordinate`, cells outside the table get zero weight
float2 vision_axis_weights(float coordinate, int cell, uint side) {
  let fraction = coordinate - float(cell);
  let floor_weight = cell >= 0 ? 1.0f - fraction : 0.0f;
  let ceil_weight = cell + 1 < int(side) ? fraction : 0.0f;
  return float2(floor_weight, ceil_weight);
}

[[Variants("T", "bf16")]]
[[Kernel]]
[[Public]]
func VisionPositionEmbedding<T : IStorageFloat>(
    Ptr<T, Access.Read> table,
    Ptr<T, Access.ReadWrite> stream,
    uint side,
    uint grid_width,
    uint grid_height,
    uint merge_size,
    uint model_dim,
    uint length,
    [[Specialize]] bool align_corners,
    [[Specialize]] bool zero_padding,
    [[Specialize]] bool width_height_order,
    [[Axis("length / 4", "256")]] uint output_index,
) {
  // Each thread adds 4 consecutive channels; model_dim must be a multiple of 4
  let first_element = output_index * 4;
  var patch = vision_patch_coordinates(first_element / model_dim, grid_width, merge_size);
  var grid_size = uint2(grid_width, grid_height);
  if (width_height_order) {
    let raster_index = patch.y * grid_width + patch.x;
    patch = uint2(raster_index % grid_height, raster_index / grid_height);
    grid_size = grid_size.yx;
  }
  let x = vision_table_coordinate(patch.x, grid_size.x, side, align_corners, zero_padding);
  let y = vision_table_coordinate(patch.y, grid_size.y, side, align_corners, zero_padding);
  let x_cell = int(floor(x));
  let y_cell = int(floor(y));
  let x0 = uint(max(x_cell, 0));
  let y0 = uint(max(y_cell, 0));
  let x1 = min(uint(x_cell + 1), side - 1);
  let y1 = min(uint(y_cell + 1), side - 1);
  let wx = vision_axis_weights(x, x_cell, side);
  let wy = vision_axis_weights(y, y_cell, side);

  uint4 corners = uint4(y0 * side + x0, y0 * side + x1, y1 * side + x0, y1 * side + x1);
  float4 weights = float4(wy.x * wx.x, wy.x * wx.y, wy.y * wx.x, wy.y * wx.y);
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
