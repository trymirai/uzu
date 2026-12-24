use uzu_engine_macros::uzu_test;

use super::WindowPartition;
use crate::encodable_block::cell_grid::CellGrid;

fn partition(
    grid: CellGrid,
    window_size: u32,
) -> WindowPartition {
    let partition = WindowPartition::new(grid, window_size);
    assert_eq!(partition.order.len(), grid.cell_count() as usize);
    assert_eq!(partition.windows.iter().map(|window| window.cell_count()).sum::<u32>(), grid.cell_count());
    for (new_row, &old_row) in partition.order.iter().enumerate() {
        assert_eq!(partition.inverse[old_row as usize] as usize, new_row);
    }
    partition
}

#[uzu_test]
fn vision_window_order() {
    let partition = partition(CellGrid::new(6, 4, 2), 4);
    assert_eq!(*partition.windows, [CellGrid::new(4, 4, 2), CellGrid::new(2, 4, 2)]);
    let order: Vec<u32> = [0..8, 12..20, 8..12, 20..24].into_iter().flatten().collect();
    assert_eq!(*partition.order, order);
}

#[uzu_test]
fn vision_window_larger_than_grid() {
    let grid = CellGrid::new(8, 6, 2);
    let partition = partition(grid, 32);
    assert_eq!(*partition.windows, [grid]);
    assert!(partition.order.iter().copied().eq(0..48));
}

#[uzu_test]
fn vision_window_sizes_match_hf() {
    // `get_vision_window_index` of HF transformers for a 74x110 (height x width) grid
    let partition = partition(CellGrid::new(110, 74, 2), 32);
    let sizes: Vec<u32> = partition.windows.iter().map(|window| window.cell_count()).collect();
    assert_eq!(sizes, [1024, 1024, 1024, 448, 1024, 1024, 1024, 448, 320, 320, 320, 140]);
}
