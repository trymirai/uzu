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
    src_pixels: *const u8,
    src_width: u32,
    src_height: u32,
    patches: *mut T,
    rows: u32,
    image_mean: *const f32,
    image_std: *const f32,
    patch_size: u32,
    merge_size: u32,
    temporal_patch_size: u32,
    #[specialize] pad_pixels: bool,
) {
    let patch_area = patch_size * patch_size;
    let patch_dim = ENCODER_IMAGE_CHANNELS * temporal_patch_size * patch_area;
    let grid_width = if pad_pixels {
        src_width.div_ceil(patch_size * merge_size) * merge_size
    } else {
        src_width / patch_size
    };

    for patch_row in 0..rows {
        for patch_col in 0..patch_dim {
            let channel = patch_col / (temporal_patch_size * patch_area);
            let y_in_patch = (patch_col % patch_area) / patch_size;
            let x_in_patch = patch_col % patch_size;

            let (patch_x, patch_y) = vision_patch_coordinates(patch_row, grid_width, merge_size);
            let y = patch_y * patch_size + y_in_patch;
            let x = patch_x * patch_size + x_in_patch;

            let pixel = if pad_pixels && (x >= src_width || y >= src_height) {
                -1.0
            } else {
                let pixel_idx = ((y * src_width + x) * ENCODER_IMAGE_CHANNELS + channel) as usize;
                f32::from(unsafe { *src_pixels.add(pixel_idx) })
            };
            let rescaled_pixel = pixel / MAX_CHANNEL_VALUE as f32;
            let output_index = (patch_row * patch_dim + patch_col) as usize;
            let channel = channel as usize;
            unsafe {
                let normalized_pixel = (rescaled_pixel - *image_mean.add(channel)) / *image_std.add(channel);
                *patches.add(output_index) = T::from(normalized_pixel).unwrap();
            }
        }
    }
}
