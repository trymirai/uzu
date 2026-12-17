use std::array;

use uzu_engine_macros::uzu_test;

use crate::{
    backends::common::{
        Backend, Context, Kernels,
        gpu_types::vision::{AlphaBackground, ENCODER_IMAGE_CHANNELS, MAX_CHANNEL_VALUE, PixelLayout},
        kernel::{VisionImagePreprocessKernel, vision_resize::ResizeTable},
    },
    tests::helpers::{
        buffer_to_vec, create_buffer, create_buffer_with_data, create_context, for_each_backend, submit_command_buffer,
    },
};

/// How far from an exact .5 the f32 sums of a backend may still round to either side
const ROUNDING_TOLERANCE: f64 = 0.01;

fn check_image_preprocess<B: Backend>(alpha_background: AlphaBackground) {
    // The Metal kernel makes 256 target pixels of a row per threadgroup, so the second one of the 300 is partial,
    // and the first one reads over 500 source columns, which it sums in chunks of 256.
    const SRC_WIDTH: u32 = 610;
    const SRC_HEIGHT: u32 = 5;
    const DST_WIDTH: u32 = 300;
    const DST_HEIGHT: u32 = 3;
    // Every alpha that is a multiple of 4 occurs, 0 included, and the channels differ from each other
    let pixels: Vec<u8> =
        (0..SRC_WIDTH * SRC_HEIGHT * PixelLayout::RGBA.pixel_size()).map(|i| (i * 73 + 41) as u8).collect();
    let x_table = ResizeTable::new(SRC_WIDTH, DST_WIDTH);
    let y_table = ResizeTable::new(SRC_HEIGHT, DST_HEIGHT);

    let ctx = create_context::<B>();
    let mut commands = ctx.create_command_buffer(None, None).unwrap();
    let source = create_buffer_with_data::<B, _>(&ctx, &pixels);
    let mut target = create_buffer::<B, u8>(&ctx, (DST_WIDTH * DST_HEIGHT * ENCODER_IMAGE_CHANNELS) as usize);
    let x_windows = create_buffer_with_data::<B, _>(&ctx, &x_table.windows);
    let x_weights = create_buffer_with_data::<B, _>(&ctx, &x_table.weights);
    let y_windows = create_buffer_with_data::<B, _>(&ctx, &y_table.windows);
    let y_weights = create_buffer_with_data::<B, _>(&ctx, &y_table.weights);
    let kernel = <B::Kernels as Kernels<B>>::VisionImagePreprocessKernel::new(
        &ctx,
        PixelLayout::RGBA,
        alpha_background.cell_size == 0,
    )
    .unwrap();
    kernel.encode(
        &source,
        SRC_WIDTH,
        SRC_HEIGHT,
        &mut target,
        DST_WIDTH,
        DST_HEIGHT,
        alpha_background,
        &x_windows,
        &x_weights,
        x_table.window_capacity,
        &y_windows,
        &y_weights,
        y_table.window_capacity,
        &mut commands,
    );
    submit_command_buffer(commands);

    let blended: Vec<[u8; 3]> = pixels
        .as_chunks::<4>()
        .0
        .iter()
        .zip(0..)
        .map(|(pixel, index)| blend_over_background(pixel, index % SRC_WIDTH, index / SRC_WIDTH, &alpha_background))
        .collect();
    let result = buffer_to_vec::<B, u8>(&ctx, &target);
    for (rgb, index) in result.as_chunks::<3>().0.iter().zip(0..) {
        let (x, y) = (index % DST_WIDTH, index / DST_WIDTH);
        let expected = resized_pixel(&blended, SRC_WIDTH, &x_table, &y_table, x, y);
        for (&actual, expected) in rgb.iter().zip(expected) {
            let lowest = round_channel(expected - ROUNDING_TOLERANCE);
            let highest = round_channel(expected + ROUNDING_TOLERANCE);
            assert!(
                (lowest..=highest).contains(&actual),
                "target pixel ({x}, {y}) is {rgb:?}, the exact value of a channel is {expected}",
            );
        }
    }
}

/// Straight-alpha source pixel over the checkerboard (the light color when cell_size = 0), rounded to integers
fn blend_over_background(
    pixel: &[u8; 4],
    x: u32,
    y: u32,
    alpha_background: &AlphaBackground,
) -> [u8; 3] {
    let cell_size = alpha_background.cell_size;
    let background = if cell_size == 0 || (x / cell_size + y / cell_size).is_multiple_of(2) {
        alpha_background.light
    } else {
        alpha_background.dark
    };
    let alpha = u32::from(pixel[3]);
    array::from_fn(|channel| {
        let weighted = u32::from(pixel[channel]) * alpha + background[channel] * (MAX_CHANNEL_VALUE - alpha);
        ((weighted + MAX_CHANNEL_VALUE / 2) / MAX_CHANNEL_VALUE) as u8
    })
}

/// Target pixel (x, y) before rounding: the blended source pixels of its windows with the table weights, in f64
fn resized_pixel(
    blended: &[[u8; 3]],
    src_width: u32,
    x_table: &ResizeTable,
    y_table: &ResizeTable,
    x: u32,
    y: u32,
) -> [f64; 3] {
    let mut pixel = [0.0; 3];
    for (source_x, weight_x) in window(x_table, x) {
        for (source_y, weight_y) in window(y_table, y) {
            let weight = f64::from(weight_x) * f64::from(weight_y);
            for (value, channel) in pixel.iter_mut().zip(blended[(source_y * src_width + source_x) as usize]) {
                *value += f64::from(channel) * weight;
            }
        }
    }
    pixel
}

/// Source pixels of the window of `target` with their weights
fn window(
    table: &ResizeTable,
    target: u32,
) -> impl Iterator<Item = (u32, f32)> {
    let first = table.windows[2 * target as usize];
    let end = table.windows[2 * target as usize + 1];
    let weights = &table.weights[(target * table.window_capacity) as usize..];
    (first..end).zip(weights.iter().copied())
}

fn round_channel(value: f64) -> u8 {
    value.clamp(0.0, f64::from(MAX_CHANNEL_VALUE)).round() as u8
}

#[uzu_test]
fn vision_image_preprocess() {
    let checkerboard = AlphaBackground {
        cell_size: 3,
        light: [230, 200, 170],
        dark: [20, 50, 80],
    };
    let solid = AlphaBackground {
        cell_size: 0,
        ..checkerboard
    };
    for alpha_background in [checkerboard, solid] {
        for_each_backend!(|B| check_image_preprocess::<B>(alpha_background));
    }
}
