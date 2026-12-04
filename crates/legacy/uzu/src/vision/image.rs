use std::io::Cursor;

use image::{DynamicImage, ImageDecoder, ImageError, ImageReader};
use shoji::types::session::vision::{VisionImage, VisionPixelLayout};

#[cfg(target_vendor = "apple")]
use super::heic::get_heic_rgba_image;

#[derive(Debug, thiserror::Error)]
pub enum VisionImageError {
    #[error("Failed to decode HEIC image: {0}")]
    Heic(&'static str),
    #[error(transparent)]
    Image(#[from] ImageError),
}

/// Decodes an image into RGB, or into straight-alpha RGBA if it has alpha; the vision model scales it and blends the
/// alpha itself
pub fn decode_image(bytes: &[u8]) -> Result<VisionImage, VisionImageError> {
    let image = get_image(bytes, image::Limits::default())?;
    let (width, height) = (image.width(), image.height());

    let (pixels, layout) = if image.color().has_alpha() {
        (image.into_rgba8().into_raw(), VisionPixelLayout::RGBA)
    } else {
        (image.into_rgb8().into_raw(), VisionPixelLayout::RGB)
    };

    Ok(VisionImage {
        pixels: pixels.into_boxed_slice(),
        layout,
        width,
        height,
    })
}

fn get_image(
    image_bytes: &[u8],
    mut limits: image::Limits,
) -> Result<DynamicImage, VisionImageError> {
    let mut reader = ImageReader::new(Cursor::new(image_bytes)).with_guessed_format().map_err(ImageError::from)?;
    if reader.format().is_none() && image_bytes.get(4..8) == Some(b"ftyp".as_slice()) {
        return Ok(DynamicImage::ImageRgba8(get_heic_rgba_image(image_bytes, limits)?));
    }

    reader.limits(limits.clone());
    let mut decoder = reader.into_decoder()?;
    limits.reserve(decoder.total_bytes())?;
    decoder.set_limits(limits)?;
    let orientation = decoder.orientation()?;

    let mut image = DynamicImage::from_decoder(decoder)?;
    image.apply_orientation(orientation);
    Ok(image)
}

#[cfg(not(target_vendor = "apple"))]
fn get_heic_rgba_image(
    _image_bytes: &[u8],
    _limits: image::Limits,
) -> Result<image::RgbaImage, VisionImageError> {
    Err(VisionImageError::Heic("supported only on Apple platforms"))
}
