#include <metal_stdlib>
#include "../common/defines.h"
#include "../common/dsl.h"
#include "../generated/vision.h"
#include "patch_grid.h"

using uzu::vision::BilinearTap;

// Adds the learned position embedding, bilinearly resized from side x side to the patch grid, to the patch embeddings.
// The table holds embeddings for a side x side patch grid.
// Other grids get them bilinearly resized, like resizing an image
//
// @param table        — learned position embeddings [side * side, model_dim]
// @param stream       — patch embeddings [rows, model_dim], updated in place
// @param x_taps       — table columns and their weights for each x of the lookup grid, see position_taps in Rust
// @param y_taps       — the same for table rows and each y of the lookup grid
// @param side         — side of the learned position grid (48)
// @param grid_width   — patch grid width
// @param grid_height  — patch grid height
// @param merge_size   — block side size for merger, sets the row order (how many patches merge in 1 token)
// @param model_dim    — embedding size
// @param length       — number of elements in stream (rows * model_dim), one thread per 4 consecutive channels;
//                       model_dim must be a multiple of 4
// @param width_height_order — sides of the lookup grid, on which patch n gets its table position (x, y).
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
    const device uzu::vision::BilinearTap* x_taps,
    const device uzu::vision::BilinearTap* y_taps,
    constant uint& side,
    constant uint& grid_width,
    constant uint& grid_height,
    constant uint& merge_size,
    constant uint& model_dim,
    constant uint& length,
    const bool width_height_order SPECIALIZE,
    const uint channel_index AXIS(model_dim / 4, 128),
    const uint row AXIS(length / model_dim, 1)
) {
  const uint channel = channel_index * 4;
  const uint first_element = row * model_dim + channel;

  uint2 patch_position = vision_patch_coordinates(row, grid_width, merge_size);
  if (width_height_order) {
    const uint raster_index = patch_position.y * grid_width + patch_position.x;
    patch_position = uint2(raster_index % grid_height, raster_index / grid_height);
  }
  const BilinearTap x_tap = x_taps[patch_position.x];
  const BilinearTap y_tap = y_taps[patch_position.y];

  // accumulated in float, rounded to T once when added to the stream
  float4 embedding = float4(0.0f);
  METAL_PRAGMA_UNROLL
  for (uint i = 0; i < 4; ++i) {
    const uint table_row = y_tap.cells[i / 2] * side + x_tap.cells[i % 2];
    const float weight = y_tap.weights[i / 2] * x_tap.weights[i % 2];
    embedding += float4(*reinterpret_cast<const device vec<T, 4>*>(table + table_row * model_dim + channel)) * weight;
  }
  device vec<T, 4>* output = reinterpret_cast<device vec<T, 4>*>(stream + first_element);
  *output = vec<T, 4>(float4(*output) + embedding);
}
