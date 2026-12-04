use crate::backends::common::gpu_types::vision::{AlphaBackground, PixelLayout};

/// See `metal/kernel/vision/color.h`.
#[repr(u8)]
#[derive(Clone, Copy)]
pub enum ColorChannel {
    Red = 0,
    Green = 1,
    Blue = 2,
    Alpha = 3,
}

/// `pixel` starts at the first byte of the pixel.
pub fn get_channel(
    pixel: &[u8],
    pixel_layout: PixelLayout,
    channel: ColorChannel,
) -> u32 {
    let offset = match pixel_layout {
        PixelLayout::RGBA => match channel {
            ColorChannel::Red => 0,
            ColorChannel::Green => 1,
            ColorChannel::Blue => 2,
            ColorChannel::Alpha => 3,
        },
    };
    u32::from(pixel[offset])
}

pub fn background_alpha(
    x: u32,
    y: u32,
    alpha_background: &AlphaBackground,
) -> u32 {
    let cell_size = alpha_background.cell_size;
    if cell_size == 0 || (x / cell_size + y / cell_size).is_multiple_of(2) {
        alpha_background.light
    } else {
        alpha_background.dark
    }
}

pub fn blend_alpha(
    color: u32,
    alpha: u32,
    background: u32,
) -> u32 {
    (color * alpha + background * (255 - alpha) + 127) / 255
}
