/// Source pixels `first..end` that one target pixel reads along one axis, see `metal/kernel/vision/resize.h`.
pub struct ResizeTaps {
    pub first: u32,
    pub end: u32,
    center: f32,
    scale: f32,
    weight_sum: f32,
}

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

pub fn resize_taps(
    target: u32,
    source_size: u32,
    target_size: u32,
) -> ResizeTaps {
    let ratio = source_size as f32 / target_size as f32;
    let scale = ratio.max(1.0);
    let support = 2.0 * scale;
    let input = (target as f32 + 0.5) * ratio;

    let first = ((input - support).floor() as i32).clamp(0, source_size as i32 - 1) as u32;
    let end = ((input + support).ceil() as i32).clamp(first as i32 + 1, source_size as i32) as u32;
    let center = input - 0.5;
    let mut weight_sum = 0.0;
    for source in first..end {
        weight_sum += catmull_rom((source as f32 - center) / scale);
    }
    ResizeTaps {
        first,
        end,
        center,
        scale,
        weight_sum,
    }
}

pub fn resize_weight(
    taps: &ResizeTaps,
    source: u32,
) -> f32 {
    catmull_rom((source as f32 - taps.center) / taps.scale) / taps.weight_sum
}
