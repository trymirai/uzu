use uzu_engine_macros::uzu_test;

use super::{VisionImage, VisionImageError, VisionPixelLayout, patch_grid};
use crate::{
    config::vision::preprocessing::{
        AnyImageSizeConfig, ImageResizeConfig, ImageResizePaddingConfig, ImageResizeToTokenBudgetConfig,
    },
    encodable_block::cell_grid::CellGrid,
};

fn rgba_image(
    width: u32,
    height: u32,
    bytes: usize,
) -> VisionImage {
    VisionImage {
        width,
        height,
        pixels: vec![0; bytes].into_boxed_slice(),
        layout: VisionPixelLayout::RGBA,
    }
}

#[uzu_test]
fn vision_image_validation() {
    let grid_in_pixel_range = |width, height, bytes, patch_size, merge_size, min_pixels, max_pixels| {
        let resize = AnyImageSizeConfig::ImageResizeConfig(ImageResizeConfig {
            ty: Default::default(),
            min_pixels,
            max_pixels,
        });
        patch_grid(&rgba_image(width, height, bytes), patch_size, merge_size, 2, 64, &resize)
    };
    let grid = |width, height, bytes, patch_size, merge_size| {
        grid_in_pixel_range(width, height, bytes, patch_size, merge_size, 0, u32::MAX)
    };

    assert_eq!(grid(8, 4, 128, 2, 2).unwrap(), CellGrid::new(4, 2, 2));
    for bytes in [127, 129] {
        assert!(matches!(grid(8, 4, bytes, 2, 2), Err(VisionImageError::PixelLength { .. })));
    }
    for (width, height) in [(0, 4), (4, 0)] {
        assert!(matches!(grid(width, height, 0, 2, 2), Err(VisionImageError::InvalidDimensions { .. })));
    }
    // Sides round to multiples of the block size
    assert_eq!(grid(6, 4, 96, 2, 2).unwrap(), CellGrid::new(4, 2, 2));
    assert_eq!(grid(3, 4, 48, 2, 2).unwrap(), CellGrid::new(2, 2, 2));
    // The height rounds to 0, and the error reports the source size
    assert!(matches!(
        grid(200, 1, 800, 2, 2),
        Err(VisionImageError::InvalidDimensions {
            width: 200,
            height: 1
        })
    ));
    assert!(matches!(grid(201, 1, 804, 2, 2), Err(VisionImageError::AspectRatio { .. })));
    // The area is scaled into the pixel range
    assert_eq!(grid_in_pixel_range(8, 4, 128, 2, 2, 32, 32).unwrap(), CellGrid::new(4, 2, 2));
    assert_eq!(grid_in_pixel_range(8, 4, 128, 2, 2, 33, u32::MAX).unwrap(), CellGrid::new(6, 4, 2));
    assert_eq!(grid_in_pixel_range(8, 4, 128, 2, 2, 0, 31).unwrap(), CellGrid::new(2, 2, 2));
    for (min_pixels, max_pixels) in [(33, 40), (0, 15)] {
        assert!(matches!(
            grid_in_pixel_range(8, 4, 128, 2, 2, min_pixels, max_pixels),
            Err(VisionImageError::PixelCount { .. })
        ));
    }
    for (patch, merge) in [(0, 2), (2, 0), (u32::MAX, 2)] {
        assert!(matches!(grid(4, 4, 64, patch, merge), Err(VisionImageError::InvalidBlockSize { .. })));
    }
    assert!(matches!(grid(u32::MAX, 1, 0, 1, 1), Err(VisionImageError::ImageTooLarge)));
}

#[uzu_test]
fn vision_image_padding() {
    let padding = AnyImageSizeConfig::ImageResizePaddingConfig(ImageResizePaddingConfig {
        ty: Default::default(),
        padding_value: -1.0,
    });
    let grid = |width, height, bytes| patch_grid(&rgba_image(width, height, bytes), 2, 2, 2, 64, &padding);

    // Sides round up to multiples of the block size
    assert_eq!(grid(8, 4, 128).unwrap(), CellGrid::new(4, 2, 2));
    assert_eq!(grid(5, 9, 180).unwrap(), CellGrid::new(4, 6, 2));
    // The aspect ratio limit is for resizing only
    assert_eq!(grid(201, 1, 804).unwrap(), CellGrid::new(102, 2, 2));
    // Inkling: 40x40 blocks of 2x2 patches, one frame per patch
    for (width, height, expected) in [(640, 480, CellGrid::new(32, 24, 2)), (641, 479, CellGrid::new(34, 24, 2))] {
        let image = rgba_image(width, height, (width * height * 4) as usize);
        assert_eq!(patch_grid(&image, 20, 2, 1, 1024, &padding).unwrap(), expected);
    }
    assert!(matches!(grid(5, 9, 179), Err(VisionImageError::PixelLength { .. })));
    assert!(matches!(grid(0, 4, 0), Err(VisionImageError::InvalidDimensions { .. })));
}

/// Match HF Muse Glimmer smart_resize except when its fallback exceeds the token budget.
#[uzu_test]
fn vision_image_token_budget() {
    let budget = AnyImageSizeConfig::ImageResizeToTokenBudgetConfig(ImageResizeToTokenBudgetConfig {
        ty: Default::default(),
        max_tokens: 4096,
    });
    for (width, height, grid_width, grid_height) in [
        (640, 480, 46, 34),
        (641, 479, 46, 34),
        (1920, 1080, 138, 78),
        // The whole budget
        (1792, 1792, 128, 128),
        // Over the budget
        (4000, 3000, 146, 110),
        (3000, 4000, 110, 146),
        // Sides under a block
        (1, 1, 2, 2),
        (10, 10, 2, 2),
        (5000, 7, 358, 2),
        // No grid of this aspect ratio fits in the budget
        (200000, 7, 8192, 2),
        (7, 200000, 2, 8192),
    ] {
        let image = rgba_image(width, height, (width * height * 4) as usize);
        assert_eq!(
            patch_grid(&image, 14, 2, 2, 1536, &budget).unwrap(),
            CellGrid::new(grid_width, grid_height, 2),
            "{width}x{height}"
        );
    }
}

#[uzu_test]
fn vision_image_token_budget_rejects_zero() {
    assert!(matches!(super::token_budget_size(28, 28, 28, 0), Err(VisionImageError::ImageTooLarge)));
}
