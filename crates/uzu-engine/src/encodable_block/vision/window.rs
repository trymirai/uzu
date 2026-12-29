use crate::encodable_block::cell_grid::CellGrid;

/// Splits a patch grid into square attention windows, cut at the right and bottom edges of the grid.
///
/// Example: rows of a 6x4 patch grid with 2x2 merge blocks, split into windows of 4x4 patches:
///
///    0  1  4  5 |  8  9
///    2  3  6  7 | 10 11
///   12 13 16 17 | 20 21
///   14 15 18 19 | 22 23
///
///   window 0 (4x4): rows 0..8, 12..20
///   window 1 (2x4): rows 8..12, 20..24
pub struct WindowPartition {
    pub order: Box<[u32]>,
    pub inverse: Box<[u32]>,
    pub windows: Box<[CellGrid]>,
}

impl WindowPartition {
    pub fn new(
        grid: CellGrid,
        window_size: u32,
    ) -> Self {
        let merge_size = grid.merge_size;
        debug_assert!(window_size > 0 && window_size.is_multiple_of(merge_size));

        let block_rows = merge_size * merge_size;
        let blocks_per_row = grid.width / merge_size;
        let mut order = Vec::with_capacity(grid.cell_count() as usize);
        let mut windows = Vec::new();
        for window_y in (0..grid.height).step_by(window_size as usize) {
            for window_x in (0..grid.width).step_by(window_size as usize) {
                let window = CellGrid::new(
                    window_size.min(grid.width - window_x),
                    window_size.min(grid.height - window_y),
                    merge_size,
                );
                for y in (window_y..window_y + window.height).step_by(merge_size as usize) {
                    let first_block = y / merge_size * blocks_per_row + window_x / merge_size;
                    let first_row = first_block * block_rows;
                    order.extend(first_row..first_row + window.width * merge_size);
                }
                windows.push(window);
            }
        }

        let mut inverse = vec![0; order.len()];
        for (new_row, &old_row) in (0..).zip(&order) {
            inverse[old_row as usize] = new_row;
        }

        Self {
            order: order.into(),
            inverse: inverse.into(),
            windows: windows.into(),
        }
    }
}

#[cfg(test)]
#[path = "../../../unit/encodable_block/vision/window_test.rs"]
mod tests;
