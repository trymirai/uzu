mod decode;
#[cfg(target_vendor = "apple")]
mod heic;

pub use decode::decode_image;
