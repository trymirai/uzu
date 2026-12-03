use image::{Rgb, RgbImage, RgbaImage};

pub enum AlphaBackground {
    ChessBoard {
        cell_size: u32,
        light: u8,
        dark: u8,
    },
    Solid(u8),
}

impl AlphaBackground {
    pub const WHITE: Self = Self::Solid(u8::MAX);

    pub fn at(
        &self,
        x: u32,
        y: u32,
    ) -> u8 {
        match self {
            AlphaBackground::ChessBoard {
                cell_size,
                light,
                dark,
            } => {
                if *cell_size != 0 && (x / cell_size + y / cell_size).is_multiple_of(2) {
                    *light
                } else {
                    *dark
                }
            },
            AlphaBackground::Solid(value) => *value,
        }
    }
}

pub fn blend_alpha(
    image: RgbaImage,
    alpha_back: AlphaBackground,
) -> RgbImage {
    let mut result = RgbImage::new(image.width(), image.height());
    for ((x, y, out_pixel), in_pixel) in result.enumerate_pixels_mut().zip(image.pixels()) {
        let [red, green, blue, alpha] = in_pixel.0;
        let back = u32::from(alpha_back.at(x, y));
        let alpha = u32::from(alpha);

        let blended_red = blend(u32::from(red), alpha, back) as u8;
        let blended_green = blend(u32::from(green), alpha, back) as u8;
        let blended_blue = blend(u32::from(blue), alpha, back) as u8;
        *out_pixel = Rgb([blended_red, blended_green, blended_blue]);
    }
    result
}

/// `(C·A + B·(255 − A) + 127) / 255`: straight alpha, rounded to nearest
fn blend(
    channel: u32,
    alpha: u32,
    background: u32,
) -> u32 {
    (channel * alpha + background * (255 - alpha) + 127) / 255
}
