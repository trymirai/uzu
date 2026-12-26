use std::{array, f64::consts::PI};

use uzu_engine_macros::uzu_test;

use crate::{
    backends::common::{
        Backend, Context, Kernels,
        gpu_types::vision::{AlphaBackground, ENCODER_IMAGE_CHANNELS, MAX_CHANNEL_VALUE, PixelLayout},
        kernel::{
            VisionImagePreprocessKernel,
            vision_resize::{ResizeFilter, ResizeTable},
        },
    },
    tests::helpers::{
        buffer_to_vec, create_buffer, create_buffer_with_data, create_context, for_each_backend, submit_command_buffer,
    },
};

/// How far from an exact .5 the f32 sums of a backend may still round to either side
const ROUNDING_TOLERANCE: f64 = 0.01;

fn preprocess_image<B: Backend>(
    filter: ResizeFilter,
    pixels: &[u8],
    layout: PixelLayout,
    (src_width, src_height): (u32, u32),
    (dst_width, dst_height): (u32, u32),
    alpha_background: AlphaBackground,
) -> Vec<u8> {
    let x_table = ResizeTable::new(filter, src_width, dst_width);
    let y_table = ResizeTable::new(filter, src_height, dst_height);

    let ctx = create_context::<B>();
    let mut commands = ctx.create_command_buffer(None, None).unwrap();
    let source = create_buffer_with_data::<B, _>(&ctx, pixels);
    let mut target = create_buffer::<B, u8>(&ctx, (dst_width * dst_height * ENCODER_IMAGE_CHANNELS) as usize);
    let x_windows = create_buffer_with_data::<B, _>(&ctx, &x_table.windows);
    let x_weights = create_buffer_with_data::<B, _>(&ctx, &x_table.weights);
    let y_windows = create_buffer_with_data::<B, _>(&ctx, &y_table.windows);
    let y_weights = create_buffer_with_data::<B, _>(&ctx, &y_table.weights);
    let kernel =
        <B::Kernels as Kernels<B>>::VisionImagePreprocessKernel::new(&ctx, layout, alpha_background.cell_size == 0)
            .unwrap();
    kernel.encode(
        &source,
        src_width,
        src_height,
        &mut target,
        dst_width,
        dst_height,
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
    buffer_to_vec::<B, u8>(&ctx, &target)
}

fn check_image_preprocess<B: Backend>(
    filter: ResizeFilter,
    layout: PixelLayout,
    (src_width, src_height): (u32, u32),
    (dst_width, dst_height): (u32, u32),
    alpha_background: AlphaBackground,
) {
    let pixels = image_pixels(layout, src_width * src_height);
    let result = preprocess_image::<B>(
        filter,
        &pixels,
        layout,
        (src_width, src_height),
        (dst_width, dst_height),
        alpha_background,
    );

    let blended: Vec<[u8; 3]> = pixels
        .chunks_exact(layout.pixel_size() as usize)
        .zip(0..)
        .map(|(pixel, index)| blend_over_background(pixel, index % src_width, index / src_width, &alpha_background))
        .collect();
    for (rgb, index) in result.as_chunks::<3>().0.iter().zip(0..) {
        let (x, y) = (index % dst_width, index / dst_width);
        let expected = resized_pixel(filter, &blended, (src_width, src_height), (dst_width, dst_height), x, y);
        for (&actual, expected) in rgb.iter().zip(expected) {
            let lowest = round_channel(expected - ROUNDING_TOLERANCE);
            let highest = round_channel(expected + ROUNDING_TOLERANCE);
            assert!(
                (lowest..=highest).contains(&actual),
                "{filter:?} {layout:?} {src_width}x{src_height} -> {dst_width}x{dst_height}, {alpha_background:?}: \
                 target pixel ({x}, {y}) is {rgb:?}, the exact value of a channel is {expected}",
            );
        }
    }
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

/// Straight-alpha source pixel over the background, rounded to integers
fn blend_over_background(
    pixel: &[u8],
    x: u32,
    y: u32,
    alpha_background: &AlphaBackground,
) -> [u8; 3] {
    let cell_size = alpha_background.cell_size;
    // A solid background, of cell size 0, is the light color
    let background = if cell_size == 0 || (x / cell_size + y / cell_size).is_multiple_of(2) {
        alpha_background.light
    } else {
        alpha_background.dark
    };
    // RGB pixels are opaque
    let alpha = pixel.get(3).map_or(MAX_CHANNEL_VALUE, |&alpha| u32::from(alpha));
    array::from_fn(|channel| {
        let weighted = u32::from(pixel[channel]) * alpha + background[channel] * (MAX_CHANNEL_VALUE - alpha);
        ((weighted + MAX_CHANNEL_VALUE / 2) / MAX_CHANNEL_VALUE) as u8
    })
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

/// Lanczos filter with a = 3, the filter of Pillow's `LANCZOS`
fn lanczos(x: f64) -> f64 {
    let sinc = |x: f64| {
        if x == 0.0 {
            1.0
        } else {
            (PI * x).sin() / (PI * x)
        }
    };
    if x.abs() < 3.0 {
        sinc(x) * sinc(x / 3.0)
    } else {
        0.0
    }
}

/// Weights of all source pixels for one target pixel along one axis
fn filter_weights(
    filter: ResizeFilter,
    target: u32,
    source_size: u32,
    target_size: u32,
) -> Vec<f64> {
    let ratio = f64::from(source_size) / f64::from(target_size);
    let center = (f64::from(target) + 0.5) * ratio;
    let filter = match filter {
        ResizeFilter::CatmullRom => cubic,
        ResizeFilter::Lanczos3 => lanczos,
    };
    let weights: Vec<f64> =
        (0..source_size).map(|source| filter((f64::from(source) + 0.5 - center) / ratio.max(1.0))).collect();
    let sum: f64 = weights.iter().sum();
    weights.iter().map(|weight| weight / sum).collect()
}

/// Target pixel (x, y) before rounding: the blended source pixels with the weights of Pillow's filter, in f64
fn resized_pixel(
    filter: ResizeFilter,
    blended: &[[u8; 3]],
    (src_width, src_height): (u32, u32),
    (dst_width, dst_height): (u32, u32),
    x: u32,
    y: u32,
) -> [f64; 3] {
    let weights_x = filter_weights(filter, x, src_width, dst_width);
    let weights_y = filter_weights(filter, y, src_height, dst_height);
    let mut pixel = [0.0; 3];
    for (row, weight_y) in blended.chunks_exact(src_width as usize).zip(&weights_y) {
        for (color, weight_x) in row.iter().zip(&weights_x) {
            for (value, &channel) in pixel.iter_mut().zip(color) {
                *value += f64::from(channel) * weight_x * weight_y;
            }
        }
    }
    pixel
}

fn round_channel(value: f64) -> u8 {
    value.clamp(0.0, f64::from(MAX_CHANNEL_VALUE)).round() as u8
}

#[uzu_test]
fn vision_image_preprocess() {
    let checkerboard = AlphaBackground {
        cell_size: 2,
        light: [255, 204, 10],
        dark: [153, 0, 90],
    };
    let odd_checkerboard = AlphaBackground {
        cell_size: 3,
        light: [230, 200, 170],
        dark: [20, 50, 80],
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
        // The Metal kernel makes 256 target pixels of a row per threadgroup, so the second one of the 300 is partial,
        // and the first one reads over 500 or 1000 source columns, which it sums in chunks of 256.
        ((610, 5), (300, 3)),
        ((1200, 5), (300, 8)),
    ];
    for layout in [PixelLayout::RGB, PixelLayout::RGBA] {
        for background in [solid, checkerboard, odd_checkerboard, inkling] {
            for (source, target) in sizes {
                for filter in [ResizeFilter::CatmullRom, ResizeFilter::Lanczos3] {
                    for_each_backend!(|B| check_image_preprocess::<B>(filter, layout, source, target, background));
                }
            }
        }
    }
}

/// `VisionModel` passes RGB images of the target size to patchify without preprocessing
#[uzu_test]
fn vision_image_preprocess_same_size_rgb() {
    let background = AlphaBackground {
        cell_size: 0,
        light: [255, 204, 10],
        dark: [153, 0, 90],
    };
    for size in [(1, 1), (17, 9), (610, 5), (5, 2049)] {
        let pixels = image_pixels(PixelLayout::RGB, size.0 * size.1);
        for filter in [ResizeFilter::CatmullRom, ResizeFilter::Lanczos3] {
            for_each_backend!(|B| {
                let result = preprocess_image::<B>(filter, &pixels, PixelLayout::RGB, size, size, background);
                assert!(result == pixels, "{filter:?} preprocessing changed the pixels of a {size:?} RGB image");
            });
        }
    }
}
