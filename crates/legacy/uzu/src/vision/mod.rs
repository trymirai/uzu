#[cfg(target_vendor = "apple")]
mod heic;
mod image;

pub use image::decode_image;
