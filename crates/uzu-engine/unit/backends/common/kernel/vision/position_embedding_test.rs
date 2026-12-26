use half::bf16;
use uzu_engine_macros::uzu_test;

use super::patch_order::patch_order;
use crate::{
    backends::common::{
        Backend, CommandBufferEncoding, Context, Kernels,
        gpu_types::vision::BilinearTap,
        kernel::{VisionPositionEmbeddingKernel, vision_position_table::position_taps},
    },
    data_type::DataType,
    tests::helpers::{buffer_to_vec, create_buffer_with_data, create_context, for_each_backend, submit_command_buffer},
};

fn check_position_embedding<B: Backend>() {
    // The 4x6 grid has three rows of two 2x2 merge blocks.
    const PATCH_COUNT: usize = 4 * 6;
    let ctx = create_context::<B>();
    let mut commands = ctx.create_command_buffer(None, None).unwrap();
    // The kernel takes four channels at a time, so the model dim is a multiple of 4.
    // The 3x3 table is linear in the position and the channel, so its bilinear resize is linear too.
    const MODEL_DIM: usize = 4;
    let table: Vec<_> =
        (0..9 * MODEL_DIM).map(|i| bf16::from_f32((i / MODEL_DIM) as f32 + 0.25 * (i % MODEL_DIM) as f32)).collect();
    let table = create_buffer_with_data::<B, _>(&ctx, &table);
    let mut stream = create_buffer_with_data::<B, _>(&ctx, &[bf16::ONE; PATCH_COUNT * MODEL_DIM]);
    let x_taps = commands.allocate_constant_from_slice(&position_taps(4, 3, true, false)).unwrap();
    let y_taps = commands.allocate_constant_from_slice(&position_taps(6, 3, true, false)).unwrap();
    let pos = <B::Kernels as Kernels<B>>::VisionPositionEmbeddingKernel::new(&ctx, DataType::BF16, false).unwrap();
    pos.encode(
        &table,
        &mut stream,
        &x_taps,
        &y_taps,
        3,
        4,
        6,
        2,
        MODEL_DIM as u32,
        (PATCH_COUNT * MODEL_DIM) as u32,
        &mut commands,
    );
    drop((x_taps, y_taps));
    submit_command_buffer(commands);

    // Resize the 3x3 table to 4x6: the columns land on x = 0, 2/3, 4/3, 2 and the rows on y = 0, 2/5, .., 2.
    // The sum is rounded to BF16 once, when it is added to the stream.
    let mut expected_positions = Vec::new();
    for (px, py) in patch_order(4, 6, 2) {
        let x = px as f32 * 2.0 / 3.0;
        let y = py as f32 * 2.0 / 5.0;
        for channel in 0..MODEL_DIM {
            expected_positions.push(bf16::from_f32(1.0 + 3.0 * y + x + 0.25 * channel as f32));
        }
    }
    assert_eq!(buffer_to_vec::<B, bf16>(&ctx, &stream), expected_positions);
}

/// Weights of all table cells for one patch along one axis, as in `torch.nn.functional.interpolate`,
/// or as in `torch.nn.functional.grid_sample(padding_mode="zeros")` with `zero_padding`
fn bilinear_weights(
    patch: usize,
    patch_count: usize,
    side: usize,
    align_corners: bool,
    zero_padding: bool,
) -> Vec<f64> {
    let (patch, patch_count, last) = (patch as f64, patch_count as f64, (side - 1) as f64);
    let center = if align_corners {
        patch * last / (patch_count - 1.0).max(1.0)
    } else {
        (patch + 0.5) * side as f64 / patch_count - 0.5
    };
    let center = if zero_padding {
        center
    } else {
        center.clamp(0.0, last)
    };
    (0..side).map(|cell| (1.0 - (cell as f64 - center).abs()).max(0.0)).collect()
}

fn check_resize<B: Backend>(
    align_corners: bool,
    zero_padding: bool,
    width_height_order: bool,
    grid_width: usize,
    grid_height: usize,
    merge_size: usize,
) {
    const SIDE: usize = 5;
    const MODEL_DIM: usize = 8;
    let ctx = create_context::<B>();
    let mut commands = ctx.create_command_buffer(None, None).unwrap();
    let table: Vec<_> = (0..SIDE * SIDE * MODEL_DIM).map(|i| bf16::from_f32((i * 37 % 101) as f32 / 32.0)).collect();
    let table_buffer = create_buffer_with_data::<B, _>(&ctx, &table);
    let length = grid_width * grid_height * MODEL_DIM;
    let mut stream = create_buffer_with_data::<B, _>(&ctx, &vec![bf16::ONE; length]);
    let (lookup_width, lookup_height) = if width_height_order {
        (grid_height, grid_width)
    } else {
        (grid_width, grid_height)
    };
    let [x_taps, y_taps] = [lookup_width, lookup_height].map(|count| {
        commands
            .allocate_constant_from_slice(&position_taps(count as u32, SIDE as u32, align_corners, zero_padding))
            .unwrap()
    });
    let kernel =
        <B::Kernels as Kernels<B>>::VisionPositionEmbeddingKernel::new(&ctx, DataType::BF16, width_height_order)
            .unwrap();
    kernel.encode(
        &table_buffer,
        &mut stream,
        &x_taps,
        &y_taps,
        SIDE as u32,
        grid_width as u32,
        grid_height as u32,
        merge_size as u32,
        MODEL_DIM as u32,
        length as u32,
        &mut commands,
    );
    drop((x_taps, y_taps));
    submit_command_buffer(commands);

    let stream = buffer_to_vec::<B, bf16>(&ctx, &stream);
    let order = patch_order(grid_width, grid_height, merge_size);
    // Table lookup position (x, y) of each patch in raster order, `torch.meshgrid(xs, ys, indexing="xy")` when swapped
    let lookup: Vec<_> = (0..lookup_height).flat_map(|y| (0..lookup_width).map(move |x| (x, y))).collect();
    for ((px, py), actual) in order.into_iter().zip(stream.as_chunks::<MODEL_DIM>().0) {
        let (x, y) = lookup[py * grid_width + px];
        let weights_x = bilinear_weights(x, lookup_width, SIDE, align_corners, zero_padding);
        let weights_y = bilinear_weights(y, lookup_height, SIDE, align_corners, zero_padding);
        for (channel, actual) in actual.iter().enumerate() {
            let mut expected = 1.0;
            for (row, weight_y) in weights_y.iter().enumerate() {
                for (column, weight_x) in weights_x.iter().enumerate() {
                    let value = table[(row * SIDE + column) * MODEL_DIM + channel];
                    expected += value.to_f64() * weight_x * weight_y;
                }
            }
            // BF16 keeps 8 significant bits
            assert!(
                (actual.to_f64() - expected).abs() <= expected / 256.0,
                "align_corners = {align_corners}, zero_padding = {zero_padding}, \
                 width_height_order = {width_height_order}, {grid_width}x{grid_height}: channel {channel} of patch ({px}, {py}) is {actual}, expected {expected}"
            );
        }
    }
}

#[uzu_test]
fn vision_position_embedding() {
    for_each_backend!(|B| check_position_embedding::<B>());
}

#[uzu_test]
fn vision_position_embedding_resize() {
    // The table is 5x5: larger, smaller and mixed grids, its own size and an axis of one patch
    let grids = [(8, 8, 2), (2, 2, 2), (2, 12, 2), (6, 4, 2), (5, 5, 1), (1, 3, 1)];
    for (align_corners, zero_padding) in [(true, false), (true, true), (false, false), (false, true)] {
        for (grid_width, grid_height, merge_size) in grids {
            for width_height_order in [false, true] {
                for_each_backend!(|B| check_resize::<B>(
                    align_corners,
                    zero_padding,
                    width_height_order,
                    grid_width,
                    grid_height,
                    merge_size
                ));
            }
        }
    }
}

#[uzu_test]
fn vision_position_taps() {
    let tap = |cells, weights| BilinearTap {
        cells,
        weights,
    };
    // 4 patches over 2 cells land on -1/4, 1/4, 3/4, 5/4
    let inner = [tap([0, 1], [0.75, 0.25]), tap([0, 1], [0.25, 0.75])];
    // Cells outside the table weigh nothing
    let zeros = [tap([0, 0], [0.0, 0.75]), inner[0], inner[1], tap([1, 1], [0.75, 0.0])];
    assert_eq!(*position_taps(4, 2, false, true), zeros);
    // Without zero padding the outer patches move to the edge cells
    let nearest = [tap([0, 1], [1.0, 0.0]), inner[0], inner[1], tap([1, 1], [1.0, 0.0])];
    assert_eq!(*position_taps(4, 2, false, false), nearest);
    // Aligned corners: 0, 1/2, 1
    let aligned = [tap([0, 1], [1.0, 0.0]), tap([0, 1], [0.5, 0.5]), tap([1, 1], [1.0, 0.0])];
    assert_eq!(*position_taps(3, 2, true, false), aligned);
}
