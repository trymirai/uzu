use image::{DynamicImage, RgbImage, RgbaImage};
use objc2_core_foundation::{CFBoolean, CFData, CFDictionary, CFRetained, CFString, CFType, CGPoint, CGRect, CGSize};
use objc2_core_graphics::{
    CGBitmapContextCreate, CGColorSpace, CGContext, CGImage, CGImageAlphaInfo, kCGColorSpaceSRGB,
};
use objc2_image_io::{
    CGImageSource, kCGImageSourceCreateThumbnailFromImageAlways, kCGImageSourceCreateThumbnailWithTransform,
};

use crate::vision::VisionScalingError;

/// ImageIO applies the orientation (`irot`/`imir`) and converts colors to sRGB.
pub fn get_heic_rgb_image(
    image_bytes: &[u8],
    mut limits: image::Limits,
) -> Result<RgbImage, VisionScalingError> {
    let data = CFData::from_bytes(image_bytes);
    let source = unsafe { CGImageSource::with_data(&data, None) }.ok_or(VisionScalingError::Heic("unreadable data"))?;
    let options = full_size_options();
    let image = unsafe { source.thumbnail_at_index(0, Some(options.as_opaque())) }
        .ok_or(VisionScalingError::Heic("decoding failed"))?;

    let (width, height) = (CGImage::width(Some(&image)), CGImage::height(Some(&image)));
    let bytes_per_row = width * 4;
    limits.reserve_usize(bytes_per_row * height)?;
    let mut pixels = vec![0u8; bytes_per_row * height];
    draw_image(&image, &mut pixels, width, height)?;

    let image = RgbaImage::from_raw(width as u32, height as u32, pixels).ok_or(VisionScalingError::Heic("bad size"))?;
    Ok(DynamicImage::ImageRgba8(image).into_rgb8())
}

/// A thumbnail without a size limit is the full image, and only thumbnails apply the orientation.
fn full_size_options() -> CFRetained<CFDictionary<CFString, CFType>> {
    let keys = unsafe { [kCGImageSourceCreateThumbnailFromImageAlways, kCGImageSourceCreateThumbnailWithTransform] };
    let yes: &CFType = CFBoolean::new(true);
    CFDictionary::from_slices(&keys, &[yes, yes])
}

/// Draws `image` into `pixels` as 8-bit sRGB RGBX.
fn draw_image(
    image: &CGImage,
    pixels: &mut [u8],
    width: usize,
    height: usize,
) -> Result<(), VisionScalingError> {
    let color_space = CGColorSpace::with_name(Some(unsafe { kCGColorSpaceSRGB }))
        .ok_or(VisionScalingError::Heic("no sRGB color space"))?;
    let bitmap_info = CGImageAlphaInfo::NoneSkipLast.0;
    let context = unsafe {
        CGBitmapContextCreate(pixels.as_mut_ptr().cast(), width, height, 8, width * 4, Some(&color_space), bitmap_info)
    }
    .ok_or(VisionScalingError::Heic("no bitmap context"))?;
    let rect = CGRect::new(CGPoint::new(0.0, 0.0), CGSize::new(width as f64, height as f64));
    CGContext::draw_image(Some(&context), rect, Some(image));
    Ok(())
}
