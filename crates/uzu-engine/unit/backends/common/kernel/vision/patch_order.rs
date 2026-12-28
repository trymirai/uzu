/// (x, y) of each patch: merge blocks go row by row, and so do the patches inside each block
pub fn patch_order(
    grid_width: usize,
    grid_height: usize,
    merge_size: usize,
) -> Vec<(usize, usize)> {
    let mut order = Vec::new();
    for block_y in 0..grid_height / merge_size {
        for block_x in 0..grid_width / merge_size {
            for y in 0..merge_size {
                for x in 0..merge_size {
                    order.push((block_x * merge_size + x, block_y * merge_size + y));
                }
            }
        }
    }
    order
}
