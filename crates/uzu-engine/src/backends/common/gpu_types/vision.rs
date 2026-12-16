use bytemuck::NoUninit;

/// Color channels of a vision encoder input image (RGB)
pub const ENCODER_IMAGE_CHANNELS: u32 = 3;

pub const MAX_CHANNEL_VALUE: u32 = 255;

// `light` and `dark` are the RGB colors of the checkerboard squares used to represent transparency.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, NoUninit)]
pub struct AlphaBackground {
    pub cell_size: u32,
    pub light: [u32; 3],
    pub dark: [u32; 3],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ColorChannel {
    Red,
    Green,
    Blue,
    Alpha,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PixelLayout {
    RGB,
    RGBA,
}

impl PixelLayout {
    pub const ALL: [PixelLayout; 2] = [PixelLayout::RGB, PixelLayout::RGBA];

    pub fn pixel_size(self) -> u32 {
        match self {
            PixelLayout::RGB => 3,
            PixelLayout::RGBA => 4,
        }
    }
}
