use std::{ops::Range, slice};

use uzu_engine_macros::kernel;

use crate::backends::{
    common::gpu_types::vision::{
        AlphaBackground, ColorChannel, ENCODER_IMAGE_CHANNELS, MAX_CHANNEL_VALUE, PixelLayout,
    },
    cpu::kernel::vision::color::{background_alpha, blend_alpha, get_channel},
};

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
    x_windows: *const u32,
    x_weights: *const f32,
    x_window_capacity: u32,
    y_windows: *const u32,
    y_weights: *const f32,
    y_window_capacity: u32,
    #[specialize] src_layout: PixelLayout,
    #[specialize] solid_background: bool,
) {
    let pixel_size = src_layout.pixel_size();
    let source_length = src_width as usize * src_height as usize * pixel_size as usize;
    let target_length = dst_width as usize * dst_height as usize * ENCODER_IMAGE_CHANNELS as usize;
    let src_pixels = unsafe { slice::from_raw_parts(src_pixels, source_length) };
    let dst_pixels = unsafe { slice::from_raw_parts_mut(dst_pixels, target_length) };
    let x_windows = unsafe { slice::from_raw_parts(x_windows, 2 * dst_width as usize) };
    let x_weights = unsafe { slice::from_raw_parts(x_weights, dst_width as usize * x_window_capacity as usize) };
    let y_windows = unsafe { slice::from_raw_parts(y_windows, 2 * dst_height as usize) };
    let y_weights = unsafe { slice::from_raw_parts(y_weights, dst_height as usize * y_window_capacity as usize) };

    for y in 0..dst_height {
        let (sources_y, weights_y) = window(y_windows, y_weights, y_window_capacity, y);
        for x in 0..dst_width {
            let (sources_x, weights_x) = window(x_windows, x_weights, x_window_capacity, x);
            let mut pixel = [0.0f32; ENCODER_IMAGE_CHANNELS as usize];
            for (source_x, &weight_x) in sources_x.zip(weights_x) {
                let mut column = [0.0f32; ENCODER_IMAGE_CHANNELS as usize];
                for (source_y, &weight_y) in sources_y.clone().zip(weights_y) {
                    let pixel_idx = ((source_y * src_width + source_x) * pixel_size) as usize;
                    let pixel_ptr = &src_pixels[pixel_idx..];
                    let color = [
                        get_channel(pixel_ptr, src_layout, ColorChannel::Red),
                        get_channel(pixel_ptr, src_layout, ColorChannel::Green),
                        get_channel(pixel_ptr, src_layout, ColorChannel::Blue),
                    ];
                    let alpha = get_channel(pixel_ptr, src_layout, ColorChannel::Alpha);
                    let background = if solid_background {
                        alpha_background.light.map(|channel| channel as u8)
                    } else {
                        background_alpha(source_x, source_y, &alpha_background)
                    };
                    for (column, blended) in column.iter_mut().zip(blend_alpha(color, alpha, background)) {
                        *column += f32::from(blended) * weight_y;
                    }
                }
                for (value, column) in pixel.iter_mut().zip(column) {
                    *value += column * weight_x;
                }
            }

            let target_idx = ((y * dst_width + x) * ENCODER_IMAGE_CHANNELS) as usize;
            for (target, value) in dst_pixels[target_idx..].iter_mut().zip(pixel) {
                *target = value.clamp(0.0, MAX_CHANNEL_VALUE as f32).round() as u8;
            }
        }
    }
}

/// Source pixels of the window of `target` along one axis, and their weights
fn window<'a>(
    windows: &[u32],
    weights: &'a [f32],
    window_capacity: u32,
    target: u32,
) -> (Range<u32>, &'a [f32]) {
    let (first, end) = (windows[2 * target as usize], windows[2 * target as usize + 1]);
    let weights_first = target as usize * window_capacity as usize;
    (first..end, &weights[weights_first..weights_first + (end - first) as usize])
}
