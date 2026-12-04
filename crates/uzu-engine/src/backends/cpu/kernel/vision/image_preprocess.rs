use std::slice;

use uzu_engine_macros::kernel;

use crate::backends::{
    common::gpu_types::vision::{AlphaBackground, CHANNELS, MAX_CHANNEL_VALUE, PixelLayout},
    cpu::kernel::vision::{
        color::{ColorChannel, background_alpha, blend_alpha, get_channel},
        resize::{resize_taps, resize_weight},
    },
};

const COLOR_CHANNELS: [ColorChannel; CHANNELS as usize] = [ColorChannel::Red, ColorChannel::Green, ColorChannel::Blue];

/// Blends an RGB or RGBA image over the alpha background and resizes it with CatmullRom into an RGB image,
/// see `metal/kernel/vision/image_preprocess.metal`.
#[kernel(VisionImagePreprocess)]
pub fn vision_image_preprocess(
    pixels: *const u8,
    target: *mut u8,
    source_width: u32,
    source_height: u32,
    width: u32,
    height: u32,
    pixel_layout: PixelLayout,
    alpha_background: AlphaBackground,
) {
    let pixel_size = pixel_layout.pixel_size();
    let source_length = source_width as usize * source_height as usize * pixel_size as usize;
    let target_length = width as usize * height as usize * CHANNELS as usize;
    let pixels = unsafe { slice::from_raw_parts(pixels, source_length) };
    let target = unsafe { slice::from_raw_parts_mut(target, target_length) };

    for y in 0..height {
        let taps_y = resize_taps(y, source_height, height);
        for x in 0..width {
            let taps_x = resize_taps(x, source_width, width);
            let mut value = [0.0f32; CHANNELS as usize];
            for source_x in taps_x.first..taps_x.end {
                let mut column = [0.0f32; CHANNELS as usize];
                for source_y in taps_y.first..taps_y.end {
                    let pixel_idx = ((source_y * source_width + source_x) * pixel_size) as usize;
                    let pixel = &pixels[pixel_idx..];
                    let alpha = get_channel(pixel, pixel_layout, ColorChannel::Alpha);
                    let background = background_alpha(source_x, source_y, &alpha_background);
                    let weight = resize_weight(&taps_y, source_y);
                    for (column, channel) in column.iter_mut().zip(COLOR_CHANNELS) {
                        let blended = blend_alpha(get_channel(pixel, pixel_layout, channel), alpha, background);
                        *column += blended as f32 * weight;
                    }
                }
                let weight = resize_weight(&taps_x, source_x);
                for (value, column) in value.iter_mut().zip(column) {
                    *value += column * weight;
                }
            }

            let target_idx = ((y * width + x) * CHANNELS) as usize;
            for (target, value) in target[target_idx..].iter_mut().zip(value) {
                *target = value.clamp(0.0, MAX_CHANNEL_VALUE).round() as u8;
            }
        }
    }
}
