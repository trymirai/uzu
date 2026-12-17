use half::bf16;
use uzu_engine_macros::uzu_test;

use super::patch_order::patch_order;
use crate::{
    backends::common::{Backend, Context, Kernels, kernel::VisionPatchifyKernel},
    data_type::DataType,
    tests::helpers::{
        buffer_to_vec, create_buffer, create_buffer_with_data, create_context, for_each_backend, submit_command_buffer,
    },
};

const IMAGE_MEAN: [f32; 3] = [0.5, 0.25, 0.0];
const IMAGE_STD: [f32; 3] = [0.25, 0.5, 1.0];
// An 8x12 image makes 4x6 patches of 2x2 pixels: three rows of two 2x2 merge blocks
const PATCH_COUNT: usize = 24;
const PATCH_FRAME_DIM: usize = 3 * 2 * 2;

/// Pixels outside the image are -1 on the 0-255 scale, before rescaling and normalization
fn expected_patches(
    pixels: &[u8],
    width: usize,
    height: usize,
    frames: usize,
) -> Vec<bf16> {
    let mut expected = Vec::new();
    for (px, py) in patch_order(4, 6, 2) {
        for c in 0..3 {
            for _frame in 0..frames {
                for y in py * 2..py * 2 + 2 {
                    for x in px * 2..px * 2 + 2 {
                        let pixel = if x < width && y < height {
                            f32::from(pixels[(y * width + x) * 3 + c])
                        } else {
                            -1.0
                        };
                        expected.push(bf16::from_f32((pixel / 255.0 - IMAGE_MEAN[c]) / IMAGE_STD[c]));
                    }
                }
            }
        }
    }
    expected
}

fn check_patchify<B: Backend>() {
    const PATCH_DIM: usize = 2 * PATCH_FRAME_DIM;
    let ctx = create_context::<B>();
    let mut commands = ctx.create_command_buffer(None, None).unwrap();
    let pixels: Vec<u8> = (0..8 * 12 * 3).map(|i| (i % 251) as u8).collect();
    let rgb = create_buffer_with_data::<B, _>(&ctx, &pixels);
    let means = create_buffer_with_data::<B, _>(&ctx, &IMAGE_MEAN);
    let stds = create_buffer_with_data::<B, _>(&ctx, &IMAGE_STD);
    let mut patches = create_buffer::<B, bf16>(&ctx, PATCH_COUNT * PATCH_DIM);
    let patchify = <B::Kernels as Kernels<B>>::VisionPatchifyKernel::new(&ctx, DataType::BF16, false).unwrap();
    patchify.encode(&rgb, 8, 12, &mut patches, (PATCH_COUNT * PATCH_DIM) as u32, &means, &stds, 2, 2, 2, &mut commands);
    submit_command_buffer(commands);

    assert_eq!(buffer_to_vec::<B, bf16>(&ctx, &patches), expected_patches(&pixels, 8, 12, 2));
}

fn check_patchify_padding<B: Backend>(frames: usize) {
    // The 5x9 image pads to 8x12, so the last column and the last row of patches are padding only
    const WIDTH: usize = 5;
    const HEIGHT: usize = 9;
    let patches_length = PATCH_COUNT * PATCH_FRAME_DIM * frames;
    let ctx = create_context::<B>();
    let mut commands = ctx.create_command_buffer(None, None).unwrap();
    let pixels: Vec<u8> = (0..(WIDTH * HEIGHT * 3) as u8).collect();
    let rgb = create_buffer_with_data::<B, _>(&ctx, &pixels);
    let means = create_buffer_with_data::<B, _>(&ctx, &IMAGE_MEAN);
    let stds = create_buffer_with_data::<B, _>(&ctx, &IMAGE_STD);
    // The padding overwrites whatever the output held
    let mut patches = create_buffer_with_data::<B, _>(&ctx, &vec![bf16::ONE; patches_length]);
    let patchify = <B::Kernels as Kernels<B>>::VisionPatchifyKernel::new(&ctx, DataType::BF16, true).unwrap();
    patchify.encode(
        &rgb,
        WIDTH as u32,
        HEIGHT as u32,
        &mut patches,
        patches_length as u32,
        &means,
        &stds,
        2,
        2,
        frames as u32,
        &mut commands,
    );
    submit_command_buffer(commands);

    assert_eq!(buffer_to_vec::<B, bf16>(&ctx, &patches), expected_patches(&pixels, WIDTH, HEIGHT, frames));
}

#[uzu_test]
fn vision_patchify() {
    for_each_backend!(|B| check_patchify::<B>());
}

#[uzu_test]
fn vision_patchify_padding() {
    // Inkling patches hold one frame, Qwen patches hold two
    for frames in [1, 2] {
        for_each_backend!(|B| check_patchify_padding::<B>(frames));
    }
}
