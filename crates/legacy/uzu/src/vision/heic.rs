use image::RgbaImage;
use objc2_core_foundation::{CFBoolean, CFData, CFDictionary, CFRetained, CFString, CFType, CGPoint, CGRect, CGSize};
use objc2_core_graphics::{
    CGBitmapContextCreate, CGColorSpace, CGContext, CGImage, CGImageAlphaInfo, kCGColorSpaceSRGB,
};
use objc2_image_io::{
    CGImageSource, kCGImageSourceCreateThumbnailFromImageAlways, kCGImageSourceCreateThumbnailWithTransform,
};

use crate::vision::image::VisionImageError;

/// ImageIO applies the orientation (`irot`/`imir`) and converts colors to sRGB.
/// CoreGraphics blends transparent pixels onto white itself and returns opaque pixels.
pub fn get_heic_rgba_image(
    image_bytes: &[u8],
    mut limits: image::Limits,
) -> Result<RgbaImage, VisionImageError> {
    let data = CFData::from_bytes(image_bytes);
    let source = unsafe { CGImageSource::with_data(&data, None) }.ok_or(VisionImageError::Heic("unreadable data"))?;
    let options = full_size_options();
    let image = unsafe { source.thumbnail_at_index(0, Some(options.as_opaque())) }
        .ok_or(VisionImageError::Heic("decoding failed"))?;

    let (width, height) = (CGImage::width(Some(&image)), CGImage::height(Some(&image)));
    let bytes_per_row = width * 4;
    limits.reserve_usize(bytes_per_row * height)?;
    let mut pixels = vec![0u8; bytes_per_row * height];
    if has_alpha(&image) {
        pixels.fill(u8::MAX);
    }
    draw_image(&image, &mut pixels, width, height)?;

    RgbaImage::from_raw(width as u32, height as u32, pixels).ok_or(VisionImageError::Heic("bad size"))
}

/// A thumbnail without a size limit is the full image, and only thumbnails apply the orientation.
fn full_size_options() -> CFRetained<CFDictionary<CFString, CFType>> {
    let keys = unsafe { [kCGImageSourceCreateThumbnailFromImageAlways, kCGImageSourceCreateThumbnailWithTransform] };
    let yes: &CFType = CFBoolean::new(true);
    CFDictionary::from_slices(&keys, &[yes, yes])
}

/// Draws `image` onto `pixels` as opaque 8-bit sRGB RGBA.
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

fn has_alpha(image: &CGImage) -> bool {
    let alpha_info = CGImage::alpha_info(Some(image));
    ![CGImageAlphaInfo::None, CGImageAlphaInfo::NoneSkipLast, CGImageAlphaInfo::NoneSkipFirst].contains(&alpha_info)
}
