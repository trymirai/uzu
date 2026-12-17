use crate::backends::common::gpu_types::vision::{AlphaBackground, ColorChannel, MAX_CHANNEL_VALUE, PixelLayout};

/// `pixel` starts at the first byte of the pixel.
pub fn get_channel(
    pixel: &[u8],
    pixel_layout: PixelLayout,
    channel: ColorChannel,
) -> u8 {
    match pixel_layout {
        PixelLayout::RGB => match channel {
            ColorChannel::Red => pixel[0],
            ColorChannel::Green => pixel[1],
            ColorChannel::Blue => pixel[2],
            ColorChannel::Alpha => MAX_CHANNEL_VALUE as u8,
        },
        PixelLayout::RGBA => match channel {
            ColorChannel::Red => pixel[0],
            ColorChannel::Green => pixel[1],
            ColorChannel::Blue => pixel[2],
            ColorChannel::Alpha => pixel[3],
        },
    }
}

pub fn background_alpha(
    x: u32,
    y: u32,
    alpha_background: &AlphaBackground,
) -> [u8; 3] {
    let cell_size = alpha_background.cell_size;
    let color = if cell_size == 0 || (x / cell_size + y / cell_size).is_multiple_of(2) {
        alpha_background.light
    } else {
        alpha_background.dark
    };
    [color[0] as u8, color[1] as u8, color[2] as u8]
}

pub fn blend_alpha(
    color: [u8; 3],
    alpha: u8,
    background: [u8; 3],
) -> [u8; 3] {
    let alpha = u32::from(alpha);
    let mut blended = [0; 3];
    for ((blended, color), background) in blended.iter_mut().zip(color).zip(background) {
        // The products don't fit into 8 bits
        let weighted = u32::from(color) * alpha + u32::from(background) * (MAX_CHANNEL_VALUE - alpha);
        *blended = ((weighted + MAX_CHANNEL_VALUE / 2) / MAX_CHANNEL_VALUE) as u8;
    }
    blended
}
