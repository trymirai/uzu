// How AttentionPrepare rotates queries and keys.
//
// - `None`: no rotation.
// - `Sequential`: every pair rotates by the row's position.
// - `ContiguousGrid`: rows are cells of `RoPEGridParams` grids; each axis (position, row, column) takes a contiguous
//   run of pairs.
// - `InterleavedGrid`: like `ContiguousGrid`, but the axes alternate pair by pair (position, row, column, ...).
enum RoPEKind : uint32_t {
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
struct RoPEGridParams {
  uint class_rows;
  uint first_cell;
  uint grid_width;
  uint grid_height;
  uint height_pairs;
  uint width_pairs;
  uint merge_size;
  uint is_width_first;
  uint has_adjacent_pairs;
};