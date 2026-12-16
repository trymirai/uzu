use half::bf16;
use uzu_engine_macros::uzu_test;

use crate::{
    backends::common::{
        Backend, Context, Kernels,
        gpu_types::vision::{AlphaBackground, PixelLayout},
        kernel::{
            VisionHeadPaddingKernel, VisionImagePreprocessKernel, VisionPatchifyKernel, VisionPositionEmbeddingKernel,
            vision_resize::ResizeTable,
        },
    },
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

/// (x, y) of each patch: merge blocks go row by row, and so do the patches inside each block
fn patch_order(
    grid_width: usize,
    grid_height: usize,
    merge_size: usize,
) -> Vec<(usize, usize)> {
    let mut order = Vec::new();
    for block_y in 0..grid_height / merge_size {
        for block_x in 0..grid_width / merge_size {
            for y in 0..merge_size {
                for x in 0..merge_size {
                    order.push((block_x * merge_size + x, block_y * merge_size + y));
                }
            }
        }
    }
    order
}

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

fn check_kernels<B: Backend>() {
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

    // The kernels take four channels at a time, so the model dim is a multiple of 4.
    // The 3x3 table is linear in the position and the channel, so its bilinear resize is linear too.
    const MODEL_DIM: usize = 4;
    let table: Vec<_> =
        (0..9 * MODEL_DIM).map(|i| bf16::from_f32((i / MODEL_DIM) as f32 + 0.25 * (i % MODEL_DIM) as f32)).collect();
    let table = create_buffer_with_data::<B, _>(&ctx, &table);
    let mut stream = create_buffer_with_data::<B, _>(&ctx, &[bf16::ONE; PATCH_COUNT * MODEL_DIM]);
    let pos = <B::Kernels as Kernels<B>>::VisionPositionEmbeddingKernel::new(&ctx, DataType::BF16, true).unwrap();
    pos.encode(&table, &mut stream, 3, 4, 6, 2, MODEL_DIM as u32, (PATCH_COUNT * MODEL_DIM) as u32, &mut commands);
    submit_command_buffer(commands);

    assert_eq!(buffer_to_vec::<B, bf16>(&ctx, &patches), expected_patches(&pixels, 8, 12, 2));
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

/// Source pixels with noisy colors and alphas from transparent to opaque
fn image_pixels(
    layout: PixelLayout,
    pixel_count: u32,
) -> Vec<u8> {
    let mut pixels = Vec::new();
    for pixel in 0..pixel_count {
        pixels.extend([0, 71, 142].map(|offset| ((pixel * 97 + offset) % 256) as u8));
        if layout == PixelLayout::RGBA {
            pixels.push([0, 1, 128, 254, 255][pixel as usize % 5]);
        }
    }
    pixels
}

/// Source colors over the alpha background, rounded to 8 bits
fn blended_colors(
    pixels: &[u8],
    layout: PixelLayout,
    width: u32,
    background: AlphaBackground,
) -> Vec<[f64; 3]> {
    let mut blended = Vec::new();
    for (index, pixel) in pixels.chunks_exact(layout.pixel_size() as usize).enumerate() {
        let (x, y) = (index as u32 % width, index as u32 / width);
        let cell_size = background.cell_size;
        let is_dark = cell_size != 0 && x / cell_size % 2 != y / cell_size % 2;
        let behind = if is_dark {
            background.dark
        } else {
            background.light
        };
        let alpha = pixel.get(3).map_or(1.0, |&alpha| f64::from(alpha) / 255.0);
        blended.push([0, 1, 2].map(|c| (f64::from(pixel[c]) * alpha + f64::from(behind[c]) * (1.0 - alpha)).round()));
    }
    blended
}

/// Bicubic convolution with a = -0.5, the filter of Pillow's `BICUBIC`
fn cubic(x: f64) -> f64 {
    let x = x.abs();
    if x < 1.0 {
        1.5 * x.powi(3) - 2.5 * x.powi(2) + 1.0
    } else if x < 2.0 {
        -0.5 * x.powi(3) + 2.5 * x.powi(2) - 4.0 * x + 2.0
    } else {
        0.0
    }
}

/// Weights of all source pixels for one target pixel along one axis
fn bicubic_weights(
    target: u32,
    source_size: u32,
    target_size: u32,
) -> Vec<f64> {
    let ratio = f64::from(source_size) / f64::from(target_size);
    let center = (f64::from(target) + 0.5) * ratio;
    let weights: Vec<f64> =
        (0..source_size).map(|source| cubic((f64::from(source) + 0.5 - center) / ratio.max(1.0))).collect();
    let sum: f64 = weights.iter().sum();
    weights.iter().map(|weight| weight / sum).collect()
}

fn check_image_preprocess<B: Backend>(
    layout: PixelLayout,
    (src_width, src_height): (u32, u32),
    (dst_width, dst_height): (u32, u32),
    background: AlphaBackground,
) {
    let ctx = create_context::<B>();
    let mut commands = ctx.create_command_buffer(None, None).unwrap();
    let pixels = image_pixels(layout, src_width * src_height);
    let source = create_buffer_with_data::<B, _>(&ctx, &pixels);
    let mut target = create_buffer::<B, u8>(&ctx, (dst_width * dst_height * 3) as usize);
    let x_table = ResizeTable::new(src_width, dst_width);
    let y_table = ResizeTable::new(src_height, dst_height);
    let x_windows = create_buffer_with_data::<B, _>(&ctx, &x_table.windows);
    let x_weights = create_buffer_with_data::<B, _>(&ctx, &x_table.weights);
    let y_windows = create_buffer_with_data::<B, _>(&ctx, &y_table.windows);
    let y_weights = create_buffer_with_data::<B, _>(&ctx, &y_table.weights);
    let kernel = <B::Kernels as Kernels<B>>::VisionImagePreprocessKernel::new(&ctx, layout).unwrap();
    kernel.encode(
        &source,
        src_width,
        src_height,
        &mut target,
        dst_width,
        dst_height,
        background,
        &x_windows,
        &x_weights,
        x_table.window_capacity,
        &y_windows,
        &y_weights,
        y_table.window_capacity,
        &mut commands,
    );
    submit_command_buffer(commands);

    let actual = buffer_to_vec::<B, u8>(&ctx, &target);
    let blended = blended_colors(&pixels, layout, src_width, background);
    for y in 0..dst_height {
        let weights_y = bicubic_weights(y, src_height, dst_height);
        for x in 0..dst_width {
            let weights_x = bicubic_weights(x, src_width, dst_width);
            let mut expected = [0.0; 3];
            for (row, weight_y) in blended.chunks_exact(src_width as usize).zip(&weights_y) {
                for (color, weight_x) in row.iter().zip(&weights_x) {
                    for c in 0..3 {
                        expected[c] += color[c] * weight_x * weight_y;
                    }
                }
            }
            for c in 0..3 {
                let actual = actual[((y * dst_width + x) * 3) as usize + c];
                let expected = expected[c].clamp(0.0, 255.0);
                // The kernels sum in f32, so a value next to .5 may round either way
                assert!(
                    (f64::from(actual) - expected).abs() < 0.501,
                    "{layout:?} {src_width}x{src_height} -> {dst_width}x{dst_height}, {background:?}: \
                     channel {c} of ({x}, {y}) is {actual}, expected {expected}"
                );
            }
        }
    }
}

/// Weights of all table cells for one patch along one axis, as in `torch.nn.functional.interpolate`
fn bilinear_weights(
    patch: usize,
    patch_count: usize,
    side: usize,
    align_corners: bool,
) -> Vec<f64> {
    let (patch, patch_count, last) = (patch as f64, patch_count as f64, (side - 1) as f64);
    let center = if align_corners {
        patch * last / (patch_count - 1.0).max(1.0)
    } else {
        (patch + 0.5) * side as f64 / patch_count - 0.5
    };
    let center = center.clamp(0.0, last);
    (0..side).map(|cell| (1.0 - (cell as f64 - center).abs()).max(0.0)).collect()
}

fn check_position_embedding<B: Backend>(
    align_corners: bool,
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
    let kernel =
        <B::Kernels as Kernels<B>>::VisionPositionEmbeddingKernel::new(&ctx, DataType::BF16, align_corners).unwrap();
    kernel.encode(
        &table_buffer,
        &mut stream,
        SIDE as u32,
        grid_width as u32,
        grid_height as u32,
        merge_size as u32,
        MODEL_DIM as u32,
        length as u32,
        &mut commands,
    );
    submit_command_buffer(commands);

    let stream = buffer_to_vec::<B, bf16>(&ctx, &stream);
    let order = patch_order(grid_width, grid_height, merge_size);
    for ((px, py), actual) in order.into_iter().zip(stream.as_chunks::<MODEL_DIM>().0) {
        let weights_x = bilinear_weights(px, grid_width, SIDE, align_corners);
        let weights_y = bilinear_weights(py, grid_height, SIDE, align_corners);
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
                "align_corners = {align_corners}, {grid_width}x{grid_height}: channel {channel} of patch ({px}, {py}) \
                 is {actual}, expected {expected}"
            );
        }
    }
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
    // Inkling patches hold one frame, Qwen patches hold two
    for frames in [1, 2] {
        for_each_backend!(|B| check_patchify_padding::<B>(frames));
    }
}

#[uzu_test]
fn vision_image_preprocess() {
    let checkerboard = AlphaBackground {
        cell_size: 2,
        light: [255, 204, 10],
        dark: [153, 0, 90],
    };
    // A solid background ignores the dark color
    let solid = AlphaBackground {
        cell_size: 0,
        ..checkerboard
    };
    let inkling = AlphaBackground {
        cell_size: 8,
        light: [204; 3],
        dark: [153; 3],
    };
    let sizes = [
        // The source size keeps the blended pixels as they are
        ((6, 4), (6, 4)),
        ((17, 9), (17, 9)),
        ((5, 3), (8, 6)),
        ((9, 14), (4, 4)),
        // The Metal kernel makes 256 target pixels per threadgroup and reads 256 source columns at a time
        ((1200, 5), (300, 8)),
    ];
    for layout in PixelLayout::ALL {
        for background in [solid, checkerboard, inkling] {
            for (source, target) in sizes {
                for_each_backend!(|B| check_image_preprocess::<B>(layout, source, target, background));
            }
        }
    }
}

#[uzu_test]
fn vision_position_embedding() {
    // The table is 5x5: larger, smaller and mixed grids, its own size and an axis of one patch
    let grids = [(8, 8, 2), (2, 2, 2), (2, 12, 2), (5, 5, 1), (1, 3, 1)];
    for align_corners in [true, false] {
        for (grid_width, grid_height, merge_size) in grids {
            for_each_backend!(|B| check_position_embedding::<B>(align_corners, grid_width, grid_height, merge_size));
        }
    }
}

#[uzu_test]
fn vision_head_padding() {
    for_each_backend!(|B| check_head_padding::<B>());
}
