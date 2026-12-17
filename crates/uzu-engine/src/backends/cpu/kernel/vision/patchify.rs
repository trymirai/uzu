use half::bf16;
use uzu_engine_macros::kernel;

use crate::{
    backends::{
        common::gpu_types::vision::{ENCODER_IMAGE_CHANNELS, MAX_CHANNEL_VALUE},
        cpu::kernel::vision::patch_grid::vision_patch_coordinates,
    },
    data_type::DataTypeRepr,
};

/// Converts an RGB image into patch embedding input, see `metal/kernel/vision/patchify.metal`.
#[kernel(VisionPatchify)]
#[variants(T, bf16)]
pub fn vision_patchify<T: DataTypeRepr>(
    pixels: *const u8,
    patches: *mut T,
    image_mean: *const f32,
    image_std: *const f32,
    width: u32,
    patch_size: u32,
    merge_size: u32,
    temporal_patch_size: u32,
    rows: u32,
) {
    let patch_area = patch_size * patch_size;
    let patch_dim = ENCODER_IMAGE_CHANNELS * temporal_patch_size * patch_area;
    let grid_width = width / patch_size;

    for patch_row in 0..rows {
        for patch_col in 0..patch_dim {
            let channel = patch_col / (temporal_patch_size * patch_area);
            let y_in_patch = (patch_col % patch_area) / patch_size;
            let x_in_patch = patch_col % patch_size;

            let (patch_x, patch_y) = vision_patch_coordinates(patch_row, grid_width, merge_size);
            let y = patch_y * patch_size + y_in_patch;
            let x = patch_x * patch_size + x_in_patch;

            let pixel_idx = ((y * width + x) * ENCODER_IMAGE_CHANNELS + channel) as usize;
            let output_index = (patch_row * patch_dim + patch_col) as usize;
            let channel = channel as usize;
            unsafe {
                let pixel = f32::from(*pixels.add(pixel_idx)) / MAX_CHANNEL_VALUE as f32;
                let normalized_pixel = (pixel - *image_mean.add(channel)) / *image_std.add(channel);
                *patches.add(output_index) = T::from(normalized_pixel).unwrap();
            }
        }
    }
}
