use bytemuck::{NoUninit, Pod, Zeroable};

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

// Two neighbor cells of the position embedding table along one axis and their bilinear weights
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct BilinearTap {
    pub cells: [u32; 2],
    pub weights: [f32; 2],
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
    pub fn pixel_size(self) -> u32 {
        match self {
            PixelLayout::RGB => 3,
            PixelLayout::RGBA => 4,
        }
    }
}
