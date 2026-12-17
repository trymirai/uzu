use image::{DynamicImage, RgbImage};
use objc2_core_foundation::{CFBoolean, CFData, CFDictionary, CFType, CGPoint, CGRect, CGSize};
use objc2_core_graphics::{
    CGBitmapContextCreate, CGColorSpace, CGContext, CGImage, CGImageAlphaInfo, kCGColorSpaceSRGB,
};
use objc2_image_io::{
    CGImageSource, kCGImageSourceCreateThumbnailFromImageAlways, kCGImageSourceCreateThumbnailWithTransform,
};

use crate::vision::decode::VisionImageError;

/// ImageIO applies the orientation (`irot`/`imir`) and converts colors to sRGB.
/// CoreGraphics blends transparent pixels onto white itself, so the image is returned as RGB.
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

    let alpha_info = CGImage::alpha_info(Some(&image));
    let has_alpha = ![CGImageAlphaInfo::None, CGImageAlphaInfo::NoneSkipLast, CGImageAlphaInfo::NoneSkipFirst]
        .contains(&alpha_info);
    if has_alpha {
        pixels.fill(u8::MAX);
    }
    draw_image(&image, &mut pixels, width, height)?;

    // CoreGraphics can't draw 8-bit RGB into 3 bytes per pixel, so the buffer has 4.
    // NoneSkipLast leaves the fourth byte unspecified: drop it in place.
    for index in 1..width * height {
        pixels.copy_within(index * 4..index * 4 + 3, index * 3);
    }
    pixels.truncate(width * height * 3);

    let image = RgbImage::from_raw(width as u32, height as u32, pixels).ok_or(VisionImageError::Heic("bad size"))?;
    Ok(DynamicImage::ImageRgb8(image))
}

/// Draws `image` onto `pixels` as 8-bit sRGB with a trailing padding byte.
fn draw_image(
    image: &CGImage,
    pixels: &mut [u8],
    width: usize,
    height: usize,
) -> Result<(), VisionImageError> {
    let color_space = CGColorSpace::with_name(Some(unsafe { kCGColorSpaceSRGB }))
        .ok_or(VisionImageError::Heic("no sRGB color space"))?;
    let bitmap_info = CGImageAlphaInfo::NoneSkipLast.0;
    let context = unsafe {
        CGBitmapContextCreate(pixels.as_mut_ptr().cast(), width, height, 8, width * 4, Some(&color_space), bitmap_info)
    }
    .ok_or(VisionImageError::Heic("no bitmap context"))?;
    let rect = CGRect::new(CGPoint::new(0.0, 0.0), CGSize::new(width as f64, height as f64));
    CGContext::draw_image(Some(&context), rect, Some(image));
    Ok(())
}
