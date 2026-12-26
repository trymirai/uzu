use half::bf16;
use uzu_engine_macros::kernel;

use crate::{
    backends::{common::gpu_types::vision::BilinearTap, cpu::kernel::vision::patch_grid::vision_patch_coordinates},
    data_type::DataTypeRepr,
};

/// Adds the learned position embedding, bilinearly resized to the patch grid, to the patch embeddings,
/// see `metal/kernel/vision/position_embedding.metal`.
#[kernel(VisionPositionEmbedding)]
#[variants(T, bf16)]
pub fn vision_position_embedding<T: DataTypeRepr>(
    table: *const T,
    stream: *mut T,
    x_taps: *const BilinearTap,
    y_taps: *const BilinearTap,
    side: u32,
    grid_width: u32,
    grid_height: u32,
    merge_size: u32,
    model_dim: u32,
    length: u32,
    #[specialize] width_height_order: bool,
) {
    for output_index in 0..length {
        let row = output_index / model_dim;
        let channel = output_index % model_dim;

        let (mut patch_x, mut patch_y) = vision_patch_coordinates(row, grid_width, merge_size);
        if width_height_order {
            let raster_index = patch_y * grid_width + patch_x;
            (patch_x, patch_y) = (raster_index % grid_height, raster_index / grid_height);
        }
        let (x_tap, y_tap) = unsafe { (*x_taps.add(patch_x as usize), *y_taps.add(patch_y as usize)) };

        // Accumulated in f32, rounded to T once when added to the stream
        let mut embedding = 0.0;
        for (y_cell, y_weight) in y_tap.cells.into_iter().zip(y_tap.weights) {
            for (x_cell, x_weight) in x_tap.cells.into_iter().zip(x_tap.weights) {
                let table_idx = ((y_cell * side + x_cell) * model_dim + channel) as usize;
                let table_value = unsafe { (*table.add(table_idx)).to_f32().unwrap() };
                embedding += table_value * (y_weight * x_weight);
            }
        }

        unsafe {
            let stream_value = stream.add(output_index as usize);
            *stream_value = T::from((*stream_value).to_f32().unwrap() + embedding).unwrap();
        }
    }
}
