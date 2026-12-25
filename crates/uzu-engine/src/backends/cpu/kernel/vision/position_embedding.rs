use half::bf16;
use uzu_engine_macros::kernel;

use crate::{backends::cpu::kernel::vision::patch_grid::vision_patch_coordinates, data_type::DataTypeRepr};

/// `index`-th of `count` points spread evenly over `[0, side - 1]`, computed as `torch.linspace` does,
/// see `vision_linspace` in `metal/kernel/vision/position_embedding.metal`.
fn vision_linspace(
    index: u32,
    count: u32,
    side: u32,
) -> f32 {
    if count == 1 {
        return 0.0;
    }

    let end = (side - 1) as f32;
    let step = end / (count - 1) as f32;
    if index < count / 2 {
        index as f32 * step
    } else {
        end - (count - index - 1) as f32 * step
    }
}

/// Where the `index`-th of `count` patches along an axis falls in a table of `side` cells,
/// see the example in `metal/kernel/vision/position_embedding.metal`.
fn vision_table_coordinate(
    index: u32,
    count: u32,
    side: u32,
    align_corners: bool,
    zero_padding: bool,
) -> f32 {
    if align_corners {
        return vision_linspace(index, count, side);
    }

    let center = (index as f32 + 0.5) * side as f32 / count as f32 - 0.5;
    if zero_padding {
        center
    } else {
        center.clamp(0.0, (side - 1) as f32)
    }
}

/// Weights of the table cells `cell` and `cell + 1` around `coordinate`, cells outside the table get zero weight.
fn vision_axis_weights(
    coordinate: f32,
    cell: i32,
    side: u32,
) -> [f32; 2] {
    let fraction = coordinate - cell as f32;
    [
        if cell >= 0 {
            1.0 - fraction
        } else {
            0.0
        },
        if cell + 1 < side as i32 {
            fraction
        } else {
            0.0
        },
    ]
}

/// Adds the learned position embedding, bilinearly resized to the patch grid, to the patch embeddings,
/// see `metal/kernel/vision/position_embedding.metal`.
#[kernel(VisionPositionEmbedding)]
#[variants(T, bf16)]
pub fn vision_position_embedding<T: DataTypeRepr>(
    table: *const T,
    stream: *mut T,
    side: u32,
    grid_width: u32,
    grid_height: u32,
    merge_size: u32,
    model_dim: u32,
    length: u32,
    #[specialize] align_corners: bool,
    #[specialize] zero_padding: bool,
    #[specialize] width_height_order: bool,
) {
    for output_index in 0..length {
        let row = output_index / model_dim;
        let channel = output_index % model_dim;

        let (mut patch_x, mut patch_y) = vision_patch_coordinates(row, grid_width, merge_size);
        let (mut lookup_width, mut lookup_height) = (grid_width, grid_height);
        if width_height_order {
            let raster_index = patch_y * grid_width + patch_x;
            (patch_x, patch_y) = (raster_index % grid_height, raster_index / grid_height);
            (lookup_width, lookup_height) = (grid_height, grid_width);
        }
        let y = vision_table_coordinate(patch_y, lookup_height, side, align_corners, zero_padding);
        let x = vision_table_coordinate(patch_x, lookup_width, side, align_corners, zero_padding);
        let y_cell = y.floor() as i32;
        let x_cell = x.floor() as i32;
        let y_floor = y_cell.max(0) as u32;
        let x_floor = x_cell.max(0) as u32;
        let y_ceil = ((y_cell + 1) as u32).min(side - 1);
        let x_ceil = ((x_cell + 1) as u32).min(side - 1);

        let corners =
            [y_floor * side + x_floor, y_floor * side + x_ceil, y_ceil * side + x_floor, y_ceil * side + x_ceil];

        let wy = vision_axis_weights(y, y_cell, side);
        let wx = vision_axis_weights(x, x_cell, side);
        let weights = [wy[0] * wx[0], wy[0] * wx[1], wy[1] * wx[0], wy[1] * wx[1]];

        // Accumulated in f32, rounded to T once when added to the stream
        let mut embedding = 0.0;
        for (corner, weight) in corners.into_iter().zip(weights) {
            let table_idx = (corner * model_dim + channel) as usize;
            let table_value = unsafe { (*table.add(table_idx)).to_f32().unwrap() };
            embedding += table_value * weight;
        }

        unsafe {
            let stream_value = stream.add(output_index as usize);
            *stream_value = T::from((*stream_value).to_f32().unwrap() + embedding).unwrap();
        }
    }
}
