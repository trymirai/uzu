use half::bf16;
use uzu_engine_macros::kernel;

use crate::data_type::DataTypeRepr;

/// Reorders rows of a matrix, see `metal/kernel/vision/gather_rows.metal`.
#[kernel(VisionGatherRows)]
#[variants(T, bf16)]
pub fn vision_gather_rows<T: DataTypeRepr>(
    input: *const T,
    row_indices: *const u32,
    output: *mut T,
    row_size: u32,
    row_count: u32,
) {
    let row_size = row_size as usize;
    for row in 0..row_count as usize {
        unsafe {
            let source_row = *row_indices.add(row) as usize;
            input.add(source_row * row_size).copy_to_nonoverlapping(output.add(row * row_size), row_size);
        }
    }
}
