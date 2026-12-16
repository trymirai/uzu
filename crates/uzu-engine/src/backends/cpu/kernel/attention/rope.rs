use num_traits::Float;

use crate::{
    backends::{common::gpu_types::rope::RoPEGridParams, cpu::kernel::vision::patch_grid::vision_patch_coordinates},
    data_type::DataTypeRepr,
};

pub(super) fn rope_rotate(
    element: f32,
    paired: f32,
    inverse_frequencies: *const f32,
    scale: f32,
    position: u32,
    channel: usize,
    rope_dim: usize,
) -> f32 {
    let half_rope_dim = rope_dim / 2;
    let signed_paired = if channel < half_rope_dim {
        -paired
    } else {
        paired
    };
    let angle = position as f32 * unsafe { *inverse_frequencies.add(channel % half_rope_dim) };
    let (sin_val, cos_val) = angle.sin_cos();
    element * (cos_val * scale) + signed_paired * (sin_val * scale)
}

pub(super) fn mrope_coordinates(
    grid: RoPEGridParams,
    position_offset: u32,
    row: u32,
) -> [u32; 3] {
    if row < grid.class_rows {
        return [0; 3];
    }
    let cell = grid.first_cell + row - grid.class_rows;
    let grid_size = grid.grid_width * grid.grid_height;
    let (mut column, mut row) = vision_patch_coordinates(cell % grid_size, grid.grid_width, grid.merge_size);
    if grid.is_width_first != 0 {
        (column, row) = (row, column);
    }
    [position_offset + cell / grid_size * grid.grid_width.max(grid.grid_height), column, row]
}

pub(super) fn mrope_axis_offset(
    pair: u32,
    pairs: u32,
    grid_row: u32,
    grid_column: u32,
    height_pairs: u32,
    width_pairs: u32,
    interleaved_axes: bool,
) -> u32 {
    if !interleaved_axes {
        let position_pairs = pairs - height_pairs - width_pairs;
        if pair < position_pairs {
            0
        } else if pair < position_pairs + height_pairs {
            grid_row
        } else {
            grid_column
        }
    } else if pair % 3 == 1 && pair < 3 * height_pairs {
        grid_row
    } else if pair % 3 == 2 && pair < 3 * width_pairs {
        grid_column
    } else {
        0
    }
}

pub(super) fn apply_rope<ResultT: DataTypeRepr + Float, ElementT: DataTypeRepr + Float>(
    head: *const ElementT,
    inverse_frequencies: *const f32,
    scale: f32,
    position: u32,
    head_dim_idx: usize,
    rope_dim: usize,
) -> ResultT {
    let half_rope_dim = rope_dim / 2;
    let paired_idx = if head_dim_idx < half_rope_dim {
        head_dim_idx + half_rope_dim
    } else {
        head_dim_idx - half_rope_dim
    };
    let input = unsafe { (*head.add(head_dim_idx)).to_f32().unwrap() };
    let paired = unsafe { (*head.add(paired_idx)).to_f32().unwrap() };
    ResultT::from(rope_rotate(input, paired, inverse_frequencies, scale, position, head_dim_idx, rope_dim)).unwrap()
}
