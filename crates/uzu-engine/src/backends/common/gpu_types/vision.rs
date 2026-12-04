use bytemuck::NoUninit;

/// Color channels of a vision encoder input image (RGB)
pub const CHANNELS: u32 = 3;

/// Maximum value of an 8-bit color channel
pub const MAX_CHANNEL_VALUE: f32 = 255.0;

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, NoUninit)]
pub struct AlphaBackground {
    pub cell_size: u32,
    pub light: u32,
    pub dark: u32,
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
