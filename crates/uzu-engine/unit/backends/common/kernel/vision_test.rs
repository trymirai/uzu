use half::bf16;
use uzu_engine_macros::uzu_test;

use crate::{
    backends::common::{
        Backend, Context, Kernels,
        kernel::{VisionHeadPaddingKernel, VisionPatchifyKernel, VisionPositionEmbeddingKernel},
    },
    data_type::DataType,
    tests::helpers::{
        buffer_to_vec, create_buffer, create_buffer_with_data, create_context, for_each_backend, submit_command_buffer,
    },
};

fn check_kernels<B: Backend>() {
    let ctx = create_context::<B>();
    let mut commands = ctx.create_command_buffer(None, None).unwrap();
    // The 8x4 image has two side-by-side merge blocks of four 2x2 patches each.
    let pixels: Vec<u8> = (0..96).collect();
    let mean = [0.5, 0.25, 0.0];
    let std = [0.25, 0.5, 1.0];
    let rgb = create_buffer_with_data::<B, _>(&ctx, &pixels);
    let means = create_buffer_with_data::<B, _>(&ctx, &mean);
    let stds = create_buffer_with_data::<B, _>(&ctx, &std);
    let mut patches = create_buffer::<B, bf16>(&ctx, 192);
    let patchify = <B::Kernels as Kernels<B>>::VisionPatchifyKernel::new(&ctx, DataType::BF16, false).unwrap();
    patchify.encode(&rgb, 8, 4, &mut patches, 192, &means, &stds, 2, 2, 2, &mut commands);

    // The kernels take four channels at a time, so the model dim is a multiple of 4.
    // The 3x3 table is linear in the position and the channel, so its bilinear resize is linear too.
    const MODEL_DIM: usize = 4;
    let table: Vec<_> =
        (0..9 * MODEL_DIM).map(|i| bf16::from_f32((i / MODEL_DIM) as f32 + 0.25 * (i % MODEL_DIM) as f32)).collect();
    let table = create_buffer_with_data::<B, _>(&ctx, &table);
    let mut stream = create_buffer_with_data::<B, _>(&ctx, &[bf16::ONE; 8 * MODEL_DIM]);
    let pos = <B::Kernels as Kernels<B>>::VisionPositionEmbeddingKernel::new(&ctx, DataType::BF16).unwrap();
    pos.encode(&table, &mut stream, 3, 4, 2, 2, MODEL_DIM as u32, (8 * MODEL_DIM) as u32, &mut commands);
    submit_command_buffer(commands);

    let patch_order = [(0, 0), (1, 0), (0, 1), (1, 1), (2, 0), (3, 0), (2, 1), (3, 1)];
    let mut expected = Vec::new();
    for (px, py) in patch_order {
        for c in 0..3 {
            for _frame in 0..2 {
                for y in py * 2..py * 2 + 2 {
                    for x in px * 2..px * 2 + 2 {
                        let sample = f32::from(pixels[(y * 8 + x) * 3 + c]) / 255.0;
                        expected.push(bf16::from_f32((sample - mean[c]) / std[c]));
                    }
                }
            }
        }
    }
    assert_eq!(buffer_to_vec::<B, bf16>(&ctx, &patches), expected);
    // Resize the 3x3 table to 4x2: the four columns land on x = 0, 2/3, 4/3, 2 and the two rows on y = 0, 2.
    // The sum is rounded to BF16 once, when it is added to the stream.
    let mut expected_positions = Vec::new();
    for (px, py) in patch_order {
        let x = px as f32 * 2.0 / 3.0;
        let y = py as f32 * 2.0;
        for channel in 0..MODEL_DIM {
            expected_positions.push(bf16::from_f32(1.0 + 3.0 * y + x + 0.25 * channel as f32));
        }
    }
    assert_eq!(buffer_to_vec::<B, bf16>(&ctx, &stream), expected_positions);
}

fn check_patchify_padding<B: Backend>() {
    // The 5x3 image pads to 8x4: two side-by-side merge blocks of four 2x2 patches each
    const WIDTH: usize = 5;
    const HEIGHT: usize = 3;
    const PATCH_DIM: usize = 3 * 2 * 2;
    const PATCH_COUNT: usize = 8;
    let ctx = create_context::<B>();
    let mut commands = ctx.create_command_buffer(None, None).unwrap();
    let pixels: Vec<u8> = (0..(WIDTH * HEIGHT * 3) as u8).collect();
    let mean = [0.5, 0.25, 0.0];
    let std = [0.25, 0.5, 1.0];
    let rgb = create_buffer_with_data::<B, _>(&ctx, &pixels);
    let means = create_buffer_with_data::<B, _>(&ctx, &mean);
    let stds = create_buffer_with_data::<B, _>(&ctx, &std);
    // The padding overwrites whatever the output held
    let mut patches = create_buffer_with_data::<B, _>(&ctx, &[bf16::ONE; PATCH_COUNT * PATCH_DIM]);
    let patchify = <B::Kernels as Kernels<B>>::VisionPatchifyKernel::new(&ctx, DataType::BF16, true).unwrap();
    patchify.encode(
        &rgb,
        WIDTH as u32,
        HEIGHT as u32,
        &mut patches,
        (PATCH_COUNT * PATCH_DIM) as u32,
        &means,
        &stds,
        2,
        2,
        1,
        &mut commands,
    );
    submit_command_buffer(commands);

    let patch_order = [(0, 0), (1, 0), (0, 1), (1, 1), (2, 0), (3, 0), (2, 1), (3, 1)];
    let mut expected = Vec::new();
    for (px, py) in patch_order {
        for c in 0..3 {
            for y in py * 2..py * 2 + 2 {
                for x in px * 2..px * 2 + 2 {
                    // Padding is -1 on the 0-255 scale, before rescaling and normalization
                    let pixel = if x < WIDTH && y < HEIGHT {
                        f32::from(pixels[(y * WIDTH + x) * 3 + c])
                    } else {
                        -1.0
                    };
                    let sample = pixel / 255.0;
                    expected.push(bf16::from_f32((sample - mean[c]) / std[c]));
                }
            }
        }
    }
    assert_eq!(buffer_to_vec::<B, bf16>(&ctx, &patches), expected);
}

fn check_head_padding<B: Backend>() {
    const HEAD_DIM: usize = 4;
    const PADDED_HEAD_DIM: usize = 8;
    // Two rows of three heads each
    const HEAD_COUNT: usize = 6;
    let ctx = create_context::<B>();
    let mut commands = ctx.create_command_buffer(None, None).unwrap();
    let heads: Vec<_> = (1..=HEAD_COUNT * HEAD_DIM).map(|i| bf16::from_f32(i as f32)).collect();
    let input = create_buffer_with_data::<B, _>(&ctx, &heads);
    // The padding overwrites whatever the output held
    let mut padded = create_buffer_with_data::<B, _>(&ctx, &[bf16::ONE; HEAD_COUNT * PADDED_HEAD_DIM]);
    let mut restored = create_buffer::<B, bf16>(&ctx, HEAD_COUNT * HEAD_DIM);
    let kernel = <B::Kernels as Kernels<B>>::VisionHeadPaddingKernel::new(&ctx, DataType::BF16).unwrap();
    kernel.encode(
        &input,
        &mut padded,
        HEAD_DIM as u32,
        PADDED_HEAD_DIM as u32,
        (HEAD_COUNT * PADDED_HEAD_DIM) as u32,
        &mut commands,
    );
    kernel.encode(
        &padded,
        &mut restored,
        PADDED_HEAD_DIM as u32,
        HEAD_DIM as u32,
        (HEAD_COUNT * HEAD_DIM) as u32,
        &mut commands,
    );
    submit_command_buffer(commands);

    let expected_padded: Vec<_> = heads
        .as_chunks::<HEAD_DIM>()
        .0
        .iter()
        .flat_map(|head| head.iter().copied().chain([bf16::ZERO; PADDED_HEAD_DIM - HEAD_DIM]))
        .collect();
    assert_eq!(buffer_to_vec::<B, bf16>(&ctx, &padded), expected_padded);
    assert_eq!(buffer_to_vec::<B, bf16>(&ctx, &restored), heads);
}

#[uzu_test]
fn vision_kernels() {
    for_each_backend!(|B| check_kernels::<B>());
}

#[uzu_test]
fn vision_patchify_padding() {
    for_each_backend!(|B| check_patchify_padding::<B>());
}

#[uzu_test]
fn vision_head_padding() {
    for_each_backend!(|B| check_head_padding::<B>());
}
