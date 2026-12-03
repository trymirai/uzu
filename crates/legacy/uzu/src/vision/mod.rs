mod alpha;
#[cfg(target_vendor = "apple")]
mod heic;
mod image;

pub use alpha::AlphaBackground;
pub use image::image_scale;
