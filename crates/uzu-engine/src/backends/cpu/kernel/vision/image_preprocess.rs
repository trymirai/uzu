use std::slice;

use uzu_engine_macros::kernel;

use crate::backends::{
    common::gpu_types::vision::{
        AlphaBackground, ColorChannel, ENCODER_IMAGE_CHANNELS, MAX_CHANNEL_VALUE, PixelLayout,
    },
    cpu::kernel::vision::{
        color::{background_alpha, blend_alpha, get_channel},
        resize::{resize_taps, resize_weight},
    },
};

const COLOR_CHANNELS: [ColorChannel; ENCODER_IMAGE_CHANNELS as usize] =
    [ColorChannel::Red, ColorChannel::Green, ColorChannel::Blue];

/// Prepares image to patchifying, see `metal/kernel/vision/image_preprocess.metal`.
#[kernel(VisionImagePreprocess)]
pub fn vision_image_preprocess(
    src_pixels: *const u8,
    src_width: u32,
    src_height: u32,
    dst_pixels: *mut u8,
    dst_width: u32,
    dst_height: u32,
    alpha_background: AlphaBackground,
    #[specialize] src_layout: PixelLayout,
) {
    let pixel_size = src_layout.pixel_size();
    let source_length = src_width as usize * src_height as usize * pixel_size as usize;
    let target_length = dst_width as usize * dst_height as usize * ENCODER_IMAGE_CHANNELS as usize;
    let src_pixels = unsafe { slice::from_raw_parts(src_pixels, source_length) };
    let dst_pixels = unsafe { slice::from_raw_parts_mut(dst_pixels, target_length) };

    for y in 0..dst_height {
        let resize_taps_y = resize_taps(y, src_height, dst_height);
        for x in 0..dst_width {
            let resize_taps_x = resize_taps(x, src_width, dst_width);
            let mut pixel = [0.0f32; ENCODER_IMAGE_CHANNELS as usize];
            for source_x in resize_taps_x.first..resize_taps_x.end {
                let mut column = [0.0f32; ENCODER_IMAGE_CHANNELS as usize];
                for source_y in resize_taps_y.first..resize_taps_y.end {
                    let pixel_idx = ((source_y * src_width + source_x) * pixel_size) as usize;
                    let pixel_ptr = &src_pixels[pixel_idx..];
                    let alpha = get_channel(pixel_ptr, src_layout, ColorChannel::Alpha);
                    let background = background_alpha(source_x, source_y, &alpha_background);
                    let weight = resize_weight(&resize_taps_y, source_y);
                    for (column, channel) in column.iter_mut().zip(COLOR_CHANNELS) {
                        let blended = blend_alpha(get_channel(pixel_ptr, src_layout, channel), alpha, background);
                        *column += blended as f32 * weight;
                    }
                }
                let weight = resize_weight(&resize_taps_x, source_x);
                for (value, column) in pixel.iter_mut().zip(column) {
                    *value += column * weight;
                }
            }

            let target_idx = ((y * dst_width + x) * ENCODER_IMAGE_CHANNELS) as usize;
            for (target, value) in dst_pixels[target_idx..].iter_mut().zip(pixel) {
                *target = value.clamp(0.0, MAX_CHANNEL_VALUE as f32).round() as u8;
            }
        }
    }
}
