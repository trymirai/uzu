use std::f32::consts::PI;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResizeFilter {
    CatmullRom,
    Lanczos3,
}

impl ResizeFilter {
    /// The filter is nonzero for |x| < support
    fn support(self) -> f32 {
        match self {
            Self::CatmullRom => 2.0,
            Self::Lanczos3 => 3.0,
        }
    }

    fn weight(
        self,
        x: f32,
    ) -> f32 {
        match self {
            Self::CatmullRom => catmull_rom(x),
            Self::Lanczos3 => lanczos3(x),
        }
    }
}

/// CatmullRom cubic (B = 0, C = 0.5), nonzero for |x| < 2
fn catmull_rom(x: f32) -> f32 {
    let a = x.abs();
    let k = if a < 1.0 {
        9.0 * (a * a * a) - 15.0 * (a * a) + 6.0
    } else if a < 2.0 {
        -3.0 * (a * a * a) + 15.0 * (a * a) - 24.0 * a + 12.0
    } else {
        0.0
    };
    k / 6.0
}

/// Sinc windowed by a sinc 3 times wider, nonzero for |x| < 3
fn lanczos3(x: f32) -> f32 {
    if x.abs() < 3.0 {
        sinc(x) * sinc(x / 3.0)
    } else {
        0.0
    }
}

fn sinc(x: f32) -> f32 {
    if x == 0.0 {
        1.0
    } else {
        (PI * x).sin() / (PI * x)
    }
}

/// Source pixels that one target pixel reads along one axis, and what their filter weights need.
struct ResizeTaps {
    /// First source pixel of the window
    first: u32,

    /// One past the last source pixel: the window is [first, end), clamped to the image
    end: u32,

    /// Center of the target pixel in source pixel indices (source pixel i is centered at i)
    center: f32,

    /// Filter stretch: the source / target ratio when downscaling, so the filter also smooths against aliasing. 1 when upscaling
    scale: f32,

    /// Sum of the raw weights over the window, to normalize them to 1 also where the image edge clamps the window
    weight_sum: f32,
}

/// Taps of target pixel `target` when `source_size` pixels are resized to `target_size` along one axis.
fn resize_taps(
    filter: ResizeFilter,
    target: u32,
    source_size: u32,
    target_size: u32,
) -> ResizeTaps {
    let ratio = source_size as f32 / target_size as f32;
    let scale = ratio.max(1.0);
    let support = filter.support() * scale;
    let input = (target as f32 + 0.5) * ratio;

    let first = ((input - support).floor() as i32).clamp(0, source_size as i32 - 1) as u32;
    let end = ((input + support).ceil() as i32).clamp(first as i32 + 1, source_size as i32) as u32;
    let center = input - 0.5;
    let mut weight_sum = 0.0;
    for source in first..end {
        weight_sum += filter.weight((source as f32 - center) / scale);
    }
    ResizeTaps {
        first,
        end,
        center,
        scale,
        weight_sum,
    }
}

/// Normalized weight of source pixel `source` from the window of `taps`; the weights of a window sum to 1
fn resize_weight(
    filter: ResizeFilter,
    taps: &ResizeTaps,
    source: u32,
) -> f32 {
    filter.weight((source as f32 - taps.center) / taps.scale) / taps.weight_sum
}

/// Windows and weights of all target pixels along one axis, as `VisionImagePreprocess` reads them.
pub struct ResizeTable {
    /// [target_size, 2]: first and end source pixel of each window
    pub windows: Box<[u32]>,

    /// [target_size, window_capacity]: normalized weights of each window, from its first source pixel
    pub weights: Box<[f32]>,

    /// Length of the longest window
    pub window_capacity: u32,
}

impl ResizeTable {
    pub fn new(
        filter: ResizeFilter,
        source_size: u32,
        target_size: u32,
    ) -> Self {
        let taps: Vec<ResizeTaps> =
            (0..target_size).map(|target| resize_taps(filter, target, source_size, target_size)).collect();
        let window_capacity = taps.iter().map(|taps| taps.end - taps.first).max().unwrap_or(1);

        let mut windows = Vec::with_capacity(2 * taps.len());
        let mut weights = vec![0.0; taps.len() * window_capacity as usize];
        for (target_weights, taps) in weights.chunks_exact_mut(window_capacity as usize).zip(&taps) {
            windows.extend([taps.first, taps.end]);
            for (weight, source) in target_weights.iter_mut().zip(taps.first..taps.end) {
                *weight = resize_weight(filter, taps, source);
            }
        }

        Self {
            windows: windows.into(),
            weights: weights.into(),
            window_capacity,
        }
    }
}
