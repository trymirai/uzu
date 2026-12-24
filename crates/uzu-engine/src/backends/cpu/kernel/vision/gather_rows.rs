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
    length: u32,
) {
    for output_index in 0..length {
        let row = (output_index / row_size) as usize;
        let channel = (output_index % row_size) as usize;
        unsafe {
            let source_row = *row_indices.add(row) as usize;
            *output.add(output_index as usize) = *input.add(source_row * row_size as usize + channel);
        }
    }
}
