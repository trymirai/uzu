#[derive(Clone, Copy)]
pub enum VisionPixelLayout {
    RGB,
    RGBA,
}

pub struct VisionImage {
    pub pixels: Box<[u8]>,
    pub layout: VisionPixelLayout,
    pub width: u32,
    pub height: u32,
}
