use shoji::types::session::vision::{VisionImage, VisionPixelLayout};
use thiserror::Error;

use crate::{
    backends::common::gpu_types::vision::{ENCODER_IMAGE_CHANNELS, PixelLayout},
    config::vision::preprocessing::AnyImageSizeConfig,
    encodable_block::cell_grid::CellGrid,
};

const MAX_ASPECT_RATIO: f64 = 200.0;

#[derive(Debug, Error)]
pub enum VisionImageError {
    #[error("Aspect ratio too large: {width}x{height}, max ratio: {max_ratio}")]
    AspectRatio {
        width: u32,
        height: u32,
        max_ratio: f64,
    },
    #[error("Invalid vision patch size {patch_size} or spatial merge size {merge_size}")]
    InvalidBlockSize {
        patch_size: u32,
        merge_size: u32,
    },
    #[error("Image dimensions {width}x{height} are too small: a side is 0 or becomes 0 when scaled")]
    InvalidDimensions {
        width: u32,
        height: u32,
    },
    #[error("Image has {pixels} pixels, expected from {min_pixels} to {max_pixels}")]
    PixelCount {
        pixels: u32,
        min_pixels: u32,
        max_pixels: u32,
    },
    #[error("Pixel buffer contains {actual} bytes, expected {expected}")]
    PixelLength {
        actual: usize,
        expected: u32,
    },
    #[error("Image exceeds 32-bit vision kernel indexing limits")]
    ImageTooLarge,
}

/// Checks the pixel buffer, scales or pads the image size and checks the vision kernel dispatch sizes before returning
/// the patch grid of the resulting image.
pub(super) fn patch_grid(
    image: &VisionImage,
    patch_size: u32,
    merge_size: u32,
    temporal_patch_size: u32,
    model_dim: u32,
    image_size_config: &AnyImageSizeConfig,
) -> Result<CellGrid, VisionImageError> {
    let block_size =
        patch_size.checked_mul(merge_size).filter(|&size| size != 0).ok_or(VisionImageError::InvalidBlockSize {
            patch_size,
            merge_size,
        })?;
    if image.width == 0 || image.height == 0 {
        return Err(VisionImageError::InvalidDimensions {
            width: image.width,
            height: image.height,
        });
    }

    let source_pixels = image.width.checked_mul(image.height).ok_or(VisionImageError::ImageTooLarge)?;
    let source_bytes =
        source_pixels.checked_mul(pixel_layout(image.layout).pixel_size()).ok_or(VisionImageError::ImageTooLarge)?;
    if image.pixels.len() != source_bytes as usize {
        return Err(VisionImageError::PixelLength {
            actual: image.pixels.len(),
            expected: source_bytes,
        });
    }

    let (width, height) = match image_size_config {
        AnyImageSizeConfig::ImageResizeConfig(config) => {
            target_size(image.width, image.height, block_size, config.min_pixels, config.max_pixels)?
        },
        AnyImageSizeConfig::ImageResizePaddingConfig(_) => (
            image.width.checked_next_multiple_of(block_size).ok_or(VisionImageError::ImageTooLarge)?,
            image.height.checked_next_multiple_of(block_size).ok_or(VisionImageError::ImageTooLarge)?,
        ),
        AnyImageSizeConfig::ImageResizeToTokenBudgetConfig(config) => {
            token_budget_size(image.width, image.height, block_size, config.max_tokens)?
        },
    };
    if width == 0 || height == 0 {
        return Err(VisionImageError::InvalidDimensions {
            width: image.width,
            height: image.height,
        });
    }

    let pixels = width.checked_mul(height).ok_or(VisionImageError::ImageTooLarge)?;
    if let AnyImageSizeConfig::ImageResizeConfig(config) = image_size_config
        && !(config.min_pixels..=config.max_pixels).contains(&pixels)
    {
        return Err(VisionImageError::PixelCount {
            pixels,
            min_pixels: config.min_pixels,
            max_pixels: config.max_pixels,
        });
    }

    let bytes = pixels.checked_mul(ENCODER_IMAGE_CHANNELS).ok_or(VisionImageError::ImageTooLarge)?;
    bytes.checked_mul(temporal_patch_size).ok_or(VisionImageError::ImageTooLarge)?;

    let patches = (width / patch_size) * (height / patch_size);
    patches.checked_mul(model_dim).ok_or(VisionImageError::ImageTooLarge)?;

    Ok(CellGrid::new(width / patch_size, height / patch_size, merge_size))
}

pub(super) fn pixel_layout(layout: VisionPixelLayout) -> PixelLayout {
    match layout {
        VisionPixelLayout::RGB => PixelLayout::RGB,
        VisionPixelLayout::RGBA => PixelLayout::RGBA,
    }
}

/// Scales the image size as HF `smart_resize` does:
/// 1. both sides become multiples of `factor`
/// 2. the area fits in `min_pixels..=max_pixels`, keeping the aspect ratio
fn target_size(
    source_width: u32,
    source_height: u32,
    factor: u32,
    min_pixels: u32,
    max_pixels: u32,
) -> Result<(u32, u32), VisionImageError> {
    let (width, height) = (f64::from(source_width), f64::from(source_height));
    if width.max(height) / width.min(height) > MAX_ASPECT_RATIO {
        return Err(VisionImageError::AspectRatio {
            width: source_width,
            height: source_height,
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

/// Picks the image size as `smart_resize` of HF Muse Glimmer does:
/// 1. the sides in blocks of `block_size` scale down to `max_tokens` blocks, keeping the aspect ratio
/// 2. each side rounds down or up, to the grid within `max_tokens` with the closest aspect ratio
fn token_budget_size(
    source_width: u32,
    source_height: u32,
    block_size: u32,
    max_tokens: u32,
) -> Result<(u32, u32), VisionImageError> {
    let source_width = f64::from(source_width);
    let source_height = f64::from(source_height);
    if max_tokens == 0 {
        return Err(VisionImageError::ImageTooLarge);
    }
    let max_tokens = f64::from(max_tokens);

    // calculate rows and columns of block_size
    let mut columns = source_width / f64::from(block_size);
    let mut rows = source_height / f64::from(block_size);
    if rows * columns > max_tokens {
        let ratio = columns / rows;
        rows = (max_tokens / ratio).sqrt();
        columns = rows * ratio;
    }

    // find most suitable rounded rows and columns
    let source_ratio = source_height / source_width;
    let aspect_error = |(columns, rows): (f64, f64)| (rows / columns - source_ratio).abs();
    let pairs = vec![
        (columns.floor(), rows.floor()),
        (columns.ceil(), rows.floor()),
        (columns.floor(), rows.ceil()),
        (columns.ceil(), rows.ceil()),
    ];
    let (columns, rows) = pairs
        .into_iter()
        .filter(|&(columns, rows)| columns >= 1.0 && rows >= 1.0 && columns * rows <= max_tokens)
        .min_by(|&left, &right| aspect_error(left).total_cmp(&aspect_error(right)))
        // If even one block on the short side exceeds the budget, cap the long side.
        .unwrap_or(if columns >= rows {
            (max_tokens, 1.0)
        } else {
            (1.0, max_tokens)
        });

    let width = (columns as u32).checked_mul(block_size).ok_or(VisionImageError::ImageTooLarge)?;
    let height = (rows as u32).checked_mul(block_size).ok_or(VisionImageError::ImageTooLarge)?;
    Ok((width, height))
}

#[cfg(test)]
#[path = "../../../unit/encodable_block/vision/patch_grid_test.rs"]
mod tests;
