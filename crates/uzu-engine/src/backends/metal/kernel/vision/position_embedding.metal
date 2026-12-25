#include <metal_stdlib>
#include "../common/defines.h"
#include "../common/dsl.h"
#include "patch_grid.h"

// `index`-th of `count` points spread evenly over [0, side - 1], computed as torch.linspace does:
// the first half steps up from 0, the second half steps down from side - 1
METAL_FUNC float vision_linspace(uint index, uint count, uint side) {
  if (count <= 1) {
    return 0.0f;
  }

  const float end = static_cast<float>(side - 1);
  const float step = end / static_cast<float>(count - 1);
  return index < count / 2 ? static_cast<float>(index) * step : end - static_cast<float>(count - index - 1) * step;
}

// Where the `index`-th of `count` patches along an axis falls in a table of `side` cells, in table cell indices
//
// Example: count = 4, side = 2 (cell i of the table is centered at i):
//   align_corners = true:   0, 1/3, 2/3, 1         — the first and the last patch match the corner cells
//   align_corners = false:  -1/4, 1/4, 3/4, 5/4    — both grids cover the same area, patches keep their centers;
//                           without zero_padding, points beyond the edge cell centers then move to these centers:
//                           0, 1/4, 3/4, 1
METAL_FUNC float vision_table_coordinate(uint index, uint count, uint side, bool align_corners, bool zero_padding) {
  if (align_corners) {
    return vision_linspace(index, count, side);
  }

  const float center = (static_cast<float>(index) + 0.5f) * static_cast<float>(side) / static_cast<float>(count) - 0.5f;
  return zero_padding ? center : metal::clamp(center, 0.0f, static_cast<float>(side - 1));
}

// Weights of the table cells `cell` and `cell + 1` around `coordinate`, cells outside the table get zero weight
METAL_FUNC float2 vision_axis_weights(float coordinate, int cell, uint side) {
  const float fraction = coordinate - static_cast<float>(cell);
  const float floor_weight = cell >= 0 ? 1.0f - fraction : 0.0f;
  const float ceil_weight = cell + 1 < static_cast<int>(side) ? fraction : 0.0f;
  return float2(floor_weight, ceil_weight);
}

// Adds the learned position embedding, bilinearly resized from side x side to the patch grid, to the patch embeddings.
// The table holds embeddings for a side x side patch grid.
// Other grids get them bilinearly resized, like resizing an image
//
// @param table        — learned position embeddings [side * side, model_dim]
// @param stream       — patch embeddings [rows, model_dim], updated in place
// @param side         — side of the learned position grid (48)
// @param grid_width   — patch grid width
// @param grid_height  — patch grid height
// @param merge_size   — block side size for merger, sets the row order (how many patches merge in 1 token)
// @param model_dim    — embedding size
// @param length       — number of elements in stream (rows * model_dim), one thread per 4 consecutive channels;
//                       model_dim must be a multiple of 4
// @param align_corners — how patches map to table cells, see vision_table_coordinate
// @param zero_padding  — table cells beyond the edges are zeros instead of copies of the edge cells
// @param width_height_order — sides of the grid on which patch n gets its table position (x, y).
//                       Example for an image of 3x2 patches (width x height):
//                         false: 3x2 grid, (n % 3, n / 3)      true: 2x3 grid, (n % 2, n / 2)
//                           0 1 2    (0,0) (1,0) (2,0)           0 1    (0,0) (1,0)
//                           3 4 5    (0,1) (1,1) (2,1)           2 3    (0,1) (1,1)
//                                                                4 5    (0,2) (1,2)
//                         patch 2 -> (2,0)                     patch 2 -> (0,1)
template <typename T>
VARIANTS(T, bfloat)
PUBLIC KERNEL(VisionPositionEmbedding)(
    const device T* table,
    device T* stream,
    constant uint& side,
    constant uint& grid_width,
    constant uint& grid_height,
    constant uint& merge_size,
    constant uint& model_dim,
    constant uint& length,
    const bool align_corners SPECIALIZE,
    const bool zero_padding SPECIALIZE,
    const bool width_height_order SPECIALIZE,
    const uint channel_index AXIS(model_dim / 4, 128),
    const uint row AXIS(length / model_dim, 1)
) {
  const uint channel = channel_index * 4;
  const uint first_element = row * model_dim + channel;

  uint2 patch_position = vision_patch_coordinates(row, grid_width, merge_size);
  uint2 grid_size = uint2(grid_width, grid_height);
  if (width_height_order) {
    const uint raster_index = patch_position.y * grid_width + patch_position.x;
    patch_position = uint2(raster_index % grid_height, raster_index / grid_height);
    grid_size = grid_size.yx;
  }
  const float y = vision_table_coordinate(patch_position.y, grid_size.y, side, align_corners, zero_padding);
  const float x = vision_table_coordinate(patch_position.x, grid_size.x, side, align_corners, zero_padding);
  const int y_cell = static_cast<int>(metal::floor(y));
  const int x_cell = static_cast<int>(metal::floor(x));
  const uint y_floor = static_cast<uint>(max(y_cell, 0));
  const uint x_floor = static_cast<uint>(max(x_cell, 0));
  const uint y_ceil = min(static_cast<uint>(y_cell + 1), side - 1);
  const uint x_ceil = min(static_cast<uint>(x_cell + 1), side - 1);

  // 2d coordinate transforms into row number from table
  const uint corners[4] = {
      y_floor * side + x_floor,
      y_floor * side + x_ceil,
      y_ceil * side + x_floor,
      y_ceil * side + x_ceil,
  };

  // bilinear weights: the closer a point is to a neighbor, the greater that neighbor's weight
  const float2 wy = vision_axis_weights(y, y_cell, side);
  const float2 wx = vision_axis_weights(x, x_cell, side);
  const float weights[4] = {
      wy[0] * wx[0],
      wy[0] * wx[1],
      wy[1] * wx[0],
      wy[1] * wx[1],
  };

  // accumulated in float, rounded to T once when added to the stream
  float4 embedding = float4(0.0f);
  METAL_PRAGMA_UNROLL
  for (uint i = 0; i < 4; ++i) {
    const uint table_idx = corners[i] * model_dim + channel;
    embedding += float4(*reinterpret_cast<const device vec<T, 4>*>(table + table_idx)) * weights[i];
  }
  device vec<T, 4>* output = reinterpret_cast<device vec<T, 4>*>(stream + first_element);
  *output = vec<T, 4>(float4(*output) + embedding);
}