use std::io::Cursor;

use image::{DynamicImage, ImageDecoder, ImageError, ImageReader, RgbImage, imageops, imageops::FilterType};
use shoji::types::session::vision::VisionImage;

#[cfg(target_vendor = "apple")]
use super::heic::get_heic_rgb_image;
use crate::vision::{AlphaBackground, alpha::blend_alpha};

const MAX_ASPECT_RATIO: f64 = 200.0;

#[derive(Debug, thiserror::Error)]
pub enum VisionImageError {
    #[error("AlphaBackground::ChessBoard::cell_size could not be zero")]
    AlphaBackgroundCellSizeZero,
    #[error("Aspect ratio too large: {width}x{height}, max ratio: {max_ratio}")]
    AspectRatio {
        width: u32,
        height: u32,
        max_ratio: f64,
    },
    #[error("Failed to decode HEIC image: {0}")]
    Heic(&'static str),
    #[error(transparent)]
    Image(#[from] ImageError),
}

/// Decodes an image and scales it as HF `smart_resize` does:
/// 1. both sides become multiples of `factor`
/// 2. the area fits in `min_pixels..=max_pixels`, keeping the aspect ratio
pub fn image_scale(
    bytes: &[u8],
    factor: u32,
    min_pixels: u32,
    max_pixels: u32,
    alpha: AlphaBackground,
) -> Result<VisionImage, VisionImageError> {
    if matches!(
        alpha,
        AlphaBackground::ChessBoard {
            cell_size: 0,
            ..
        }
    ) {
        return Err(VisionImageError::AlphaBackgroundCellSizeZero);
    }

    let image = get_rgb_image(bytes, image::Limits::default(), alpha)?;
    let (width, height) = get_new_size(&image, factor, min_pixels, max_pixels)?;
    let image = imageops::resize(&image, width, height, FilterType::CatmullRom);
    Ok(VisionImage {
        pixels: image.into_raw().into_boxed_slice(),
        width,
        height,
    })
}

fn get_rgb_image(
    image_bytes: &[u8],
    mut limits: image::Limits,
    alpha: AlphaBackground,
) -> Result<RgbImage, VisionImageError> {
    let mut reader = ImageReader::new(Cursor::new(image_bytes)).with_guessed_format().map_err(ImageError::from)?;
    if reader.format().is_none() && image_bytes.get(4..8) == Some(b"ftyp".as_slice()) {
        return get_heic_rgb_image(image_bytes, limits, alpha);
    }

    reader.limits(limits.clone());
    let mut decoder = reader.into_decoder()?;
    limits.reserve(decoder.total_bytes())?;
    decoder.set_limits(limits)?;
    let orientation = decoder.orientation()?;

    let mut image = DynamicImage::from_decoder(decoder)?;
    image.apply_orientation(orientation);
    if image.color().has_alpha() {
        Ok(blend_alpha(image.into_rgba8(), alpha))
    } else {
        Ok(image.into_rgb8())
    }
}

#[cfg(not(target_vendor = "apple"))]
fn get_heic_rgb_image(
    _image_bytes: &[u8],
    _limits: image::Limits,
    _alpha: AlphaBackground,
) -> Result<RgbImage, VisionImageError> {
    Err(VisionImageError::Heic("supported only on Apple platforms"))
}

fn get_new_size(
    image: &RgbImage,
    factor: u32,
    min_pixels: u32,
    max_pixels: u32,
) -> Result<(u32, u32), VisionImageError> {
    let (width, height) = (f64::from(image.width()), f64::from(image.height()));
    if width.max(height) / width.min(height) > MAX_ASPECT_RATIO {
        return Err(VisionImageError::AspectRatio {
            width: image.width(),
            height: image.height(),
            max_ratio: MAX_ASPECT_RATIO,
        });
    }

    let factor = f64::from(factor);
    let min_pixels = f64::from(min_pixels);
    let max_pixels = f64::from(max_pixels);
    let mut new_width = (width / factor).round_ties_even() * factor;
    let mut new_height = (height / factor).round_ties_even() * factor;
    if new_width * new_height > max_pixels {
        let scale = (width * height / max_pixels).sqrt();
        new_width = factor.max((width / scale / factor).floor() * factor);
        new_height = factor.max((height / scale / factor).floor() * factor);
    } else if new_width * new_height < min_pixels {
        let scale = (min_pixels / (width * height)).sqrt();
        new_width = (width * scale / factor).ceil() * factor;
        new_height = (height * scale / factor).ceil() * factor;
    }

    Ok((new_width as u32, new_height as u32))
}
