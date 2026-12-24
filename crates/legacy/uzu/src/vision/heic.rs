use image::{DynamicImage, RgbImage, RgbaImage};
use objc2_core_foundation::{CFBoolean, CFData, CFDictionary, CFType, CGPoint, CGRect, CGSize};
use objc2_core_graphics::{
    CGBitmapContextCreate, CGColorSpace, CGContext, CGImage, CGImageAlphaInfo, kCGColorSpaceSRGB,
};
use objc2_image_io::{
    CGImageSource, kCGImageSourceCreateThumbnailFromImageAlways, kCGImageSourceCreateThumbnailWithTransform,
};

use crate::vision::decode::VisionImageError;

/// ImageIO applies the orientation (`irot`/`imir`) and converts colors to sRGB.
/// Transparent images are returned as RGBA with straight alpha: the engine puts the model's background behind them.
pub fn get_heic_image(
    image_bytes: &[u8],
    mut limits: image::Limits,
) -> Result<DynamicImage, VisionImageError> {
    let data = CFData::from_bytes(image_bytes);
    let source = unsafe { CGImageSource::with_data(&data, None) }.ok_or(VisionImageError::Heic("unreadable data"))?;

    let opt_keys =
        unsafe { [kCGImageSourceCreateThumbnailFromImageAlways, kCGImageSourceCreateThumbnailWithTransform] };
    let yes: &CFType = CFBoolean::new(true);
    let options = CFDictionary::from_slices(&opt_keys, &[yes, yes]);

    let image = unsafe { source.thumbnail_at_index(0, Some(options.as_opaque())) }
        .ok_or(VisionImageError::Heic("decoding failed"))?;

    let (width, height) = (CGImage::width(Some(&image)), CGImage::height(Some(&image)));
    let bytes_per_row = width * 4;
    limits.reserve_usize(bytes_per_row * height)?;
    let mut pixels = vec![0u8; bytes_per_row * height];

    draw_image(&image, &mut pixels, width, height)?;

    // The thumbnail has an alpha channel even when the file has none, so check the source image
    let source_image = unsafe { source.image_at_index(0, None) }.ok_or(VisionImageError::Heic("decoding failed"))?;
    let is_opaque = matches!(
        CGImage::alpha_info(Some(&source_image)),
        CGImageAlphaInfo::None | CGImageAlphaInfo::NoneSkipFirst | CGImageAlphaInfo::NoneSkipLast
    );
    let decoded = if is_opaque {
        // CoreGraphics can't draw 8-bit RGB into 3 bytes per pixel, so the buffer has 4: drop the alpha in place.
        for index in 1..width * height {
            pixels.copy_within(index * 4..index * 4 + 3, index * 3);
        }
        pixels.truncate(width * height * 3);
        RgbImage::from_raw(width as u32, height as u32, pixels).map(DynamicImage::ImageRgb8)
    } else {
        unpremultiply_alpha(&mut pixels);
        RgbaImage::from_raw(width as u32, height as u32, pixels).map(DynamicImage::ImageRgba8)
    };
    decoded.ok_or(VisionImageError::Heic("bad size"))
}

/// Restores straight alpha: CoreGraphics draws transparent images only with colors multiplied by alpha.
fn unpremultiply_alpha(pixels: &mut [u8]) {
    for [red, green, blue, alpha] in pixels.as_chunks_mut::<4>().0 {
        let alpha = u32::from(*alpha);
        if alpha == 0 {
            continue;
        }
        for color in [red, green, blue] {
            *color = ((u32::from(*color) * 255 + alpha / 2) / alpha).min(255) as u8;
        }
    }
}

/// Draws `image` onto `pixels` as 8-bit sRGB with premultiplied alpha.
fn draw_image(
    image: &CGImage,
    pixels: &mut [u8],
    width: usize,
    height: usize,
) -> Result<(), VisionImageError> {
    let color_space = CGColorSpace::with_name(Some(unsafe { kCGColorSpaceSRGB }))
        .ok_or(VisionImageError::Heic("no sRGB color space"))?;
    let bitmap_info = CGImageAlphaInfo::PremultipliedLast.0;
    let context = unsafe {
        CGBitmapContextCreate(pixels.as_mut_ptr().cast(), width, height, 8, width * 4, Some(&color_space), bitmap_info)
    }
    .ok_or(VisionImageError::Heic("no bitmap context"))?;
    let rect = CGRect::new(CGPoint::new(0.0, 0.0), CGSize::new(width as f64, height as f64));
    CGContext::draw_image(Some(&context), rect, Some(image));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_close(
        actual: &[u8],
        expected: &[u8],
    ) {
        assert_eq!(actual.len(), expected.len());
        assert!(
            actual.iter().zip(expected).all(|(&actual, &expected)| actual.abs_diff(expected) <= 4),
            "{actual:?} is not close to {expected:?}"
        );
    }

    #[test]
    fn opaque_heic_is_rgb() {
        let bytes = include_bytes!("../../tests/vision/images/opaque.heic");
        let image = get_heic_image(bytes, image::Limits::default()).unwrap();
        let DynamicImage::ImageRgb8(image) = image else {
            panic!("expected RGB, got {:?}", image.color());
        };
        assert_eq!(image.dimensions(), (64, 32));
        assert_close(&image.get_pixel(8, 16).0, &[255, 0, 0]);
        assert_close(&image.get_pixel(56, 16).0, &[255, 0, 0]);
    }

    /// The left half is red with 50% alpha, the right half is fully transparent.
    #[test]
    fn transparent_heic_is_rgba_with_straight_alpha() {
        let bytes = include_bytes!("../../tests/vision/images/transparent.heic");
        let image = get_heic_image(bytes, image::Limits::default()).unwrap();
        let DynamicImage::ImageRgba8(image) = image else {
            panic!("expected RGBA, got {:?}", image.color());
        };
        assert_eq!(image.dimensions(), (64, 32));
        assert_close(&image.get_pixel(8, 16).0, &[255, 0, 0, 128]);
        assert_close(&image.get_pixel(56, 16).0[3..], &[0]);
    }
}
