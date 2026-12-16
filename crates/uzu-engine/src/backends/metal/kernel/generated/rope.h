// Auto-generated from gpu_types/rope - do not edit manually
#pragma once

#include <metal_stdlib>
using namespace metal;

namespace uzu::rope {
// How AttentionPrepare rotates queries and keys.
//
// - `None`: no rotation.
// - `Sequential`: every pair rotates by the row's position.
// - `ContiguousGrid`: rows are cells of `RoPEGridParams` grids; each axis (position, row, column) takes a contiguous
//   run of pairs.
// - `InterleavedGrid`: like `ContiguousGrid`, but the axes alternate pair by pair (position, row, column, ...).
enum class RoPEKind : uint32_t {
  None = 0,
  Sequential = 1,
  ContiguousGrid = 2,
  InterleavedGrid = 3,
};

// M-RoPE layout of a batch: its rows are consecutive cells of a run of equal grids (a text token is a 1×1 grid).
//
// - `class_rows`: rows of class tokens before the cells; they don't rotate.
// - `first_cell`: cell of the first row after the class tokens, the next rows are the next cells.
// - `grid_width`: grid width in cells.
// - `grid_height`: grid height in cells.
// - `height_pairs`: number of pairs rotated by the cell's row.
// - `width_pairs`: number of pairs rotated by the cell's column; the rest rotate by the grid's position.
// - `merge_size`: cells within a grid go in raster order of `merge_size`×`merge_size` blocks.
// - `is_width_first`: nonzero swaps the axes: `height_pairs` rotate by the cell's column, `width_pairs` by its row.
// - `has_adjacent_pairs`: nonzero if pair `i` is channels `(2i, 2i + 1)` instead of `(i, i + rope_dim / 2)`.
typedef struct {
  uint32_t class_rows;
  uint32_t first_cell;
  uint32_t grid_width;
  uint32_t grid_height;
  uint32_t height_pairs;
  uint32_t width_pairs;
  uint32_t merge_size;
  uint32_t is_width_first;
  uint32_t has_adjacent_pairs;
} RoPEGridParams;
} // namespace uzu::rope
