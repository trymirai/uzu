use half::bf16;
use uzu_engine_macros::kernel;

#[kernel(WideResidualStep)]
pub fn wide_residual_step(
    stream: *mut f32,
    #[optional(has_update)] update: Option<*const bf16>,
    #[optional(has_update)] keep: Option<*const f32>,
    #[optional(has_update)] gain: Option<*const f32>,
    read: *const f32,
    #[optional(has_norm)] norm_scales: Option<*const f32>,
    mixed: *mut bf16,
    norm_epsilon: f32,
    batch_dim: u32,
    #[specialize] model_dim: u32,
    #[specialize] stream_count: u32,
    #[specialize] has_update: bool,
    #[specialize] has_norm: bool,
) {
    assert_eq!(update.is_some(), has_update);
    assert_eq!(norm_scales.is_some(), has_norm);
    let (model_dim, stream_count) = (model_dim as usize, stream_count as usize);
    for row in 0..batch_dim as usize {
        let mut values = vec![0.0f32; model_dim];
        for s in 0..stream_count {
            for (channel, value) in values.iter_mut().enumerate() {
                unsafe {
                    let cell = stream.add((row * stream_count + s) * model_dim + channel);
                    if let (Some(update), Some(keep), Some(gain)) = (update, keep, gain) {
                        *cell = *cell * *keep.add(s) + (*update.add(row * model_dim + channel)).to_f32() * *gain.add(s);
                    }
                    *value += *cell * *read.add(s);
                }
            }
        }
        let inverse_rms = if has_norm {
            (values.iter().map(|value| value * value).sum::<f32>() / model_dim as f32 + norm_epsilon).sqrt().recip()
        } else {
            1.0
        };
        for (channel, value) in values.iter().enumerate() {
            let scale = norm_scales.map_or(1.0, |scales| unsafe { *scales.add(channel) });
            unsafe { *mixed.add(row * model_dim + channel) = bf16::from_f32(value * inverse_rms * scale) };
        }
    }
}
