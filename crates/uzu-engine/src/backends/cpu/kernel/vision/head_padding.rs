use half::bf16;
use uzu_engine_macros::kernel;

use crate::data_type::DataTypeRepr;

/// Copies attention heads between two head widths, see `metal/kernel/vision/head_padding.metal`.
#[kernel(VisionHeadPadding)]
#[variants(T, bf16)]
pub fn vision_head_padding<T: DataTypeRepr>(
    input: *const T,
    output: *mut T,
    input_head_dim: u32,
    output_head_dim: u32,
    length: u32,
) {
    for output_index in 0..length {
        let head = (output_index / output_head_dim) as usize;
        let channel = output_index % output_head_dim;
        unsafe {
            *output.add(output_index as usize) = if channel < input_head_dim {
                *input.add(head * input_head_dim as usize + channel as usize)
            } else {
                T::zeroed()
            };
        }
    }
}
