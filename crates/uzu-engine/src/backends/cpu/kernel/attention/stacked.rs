use half::bf16;
use num_traits::Float;
use uzu_engine_macros::kernel;

use crate::data_type::DataTypeRepr;

fn log_scale(
    position: u32,
    alpha: f32,
    position_floor: u32,
) -> f32 {
    1.0 + alpha * ((position as f32 + 1.0) / position_floor as f32).max(1.0).ln()
}

#[kernel(AttentionRelativeLogits)]
#[variants(T, f32, bf16)]
pub fn attention_relative_logits<T: DataTypeRepr + Float>(
    input: *const T,
    profiles: *const f32,
    output: *mut bf16,
    suffix_length: u32,
    input_row_stride: u32,
    relative_extent: u32,
    clip_threshold: f32,
    clip_epsilon: f32,
    #[optional(has_log_scaling)] position_offset: Option<u32>,
    #[optional(has_log_scaling)] log_scaling_alpha: Option<f32>,
    #[optional(has_log_scaling)] log_scaling_position_floor: Option<u32>,
    #[specialize] num_heads: u32,
    #[specialize] num_channels: u32,
    #[specialize] has_log_scaling: bool,
) {
    let (num_heads, num_channels, extent) = (num_heads as usize, num_channels as usize, relative_extent as usize);
    let mut states = vec![0.0f32; num_channels];
    for token in 0..suffix_length as usize {
        for head in 0..num_heads {
            for (channel, state) in states.iter_mut().enumerate() {
                *state = unsafe { *input.add(token * input_row_stride as usize + head * num_channels + channel) }
                    .to_f32()
                    .unwrap();
            }
            let norm = states.iter().map(|state| state * state).sum::<f32>().sqrt();
            let mut factor = (clip_threshold / (norm + clip_epsilon)).min(1.0);
            if has_log_scaling {
                factor *= log_scale(
                    position_offset.unwrap() + token as u32,
                    log_scaling_alpha.unwrap(),
                    log_scaling_position_floor.unwrap(),
                );
            }
            for distance in 0..extent {
                let logit = states
                    .iter()
                    .enumerate()
                    .map(|(channel, state)| state * factor * unsafe { *profiles.add(channel * extent + distance) })
                    .sum::<f32>();
                unsafe { *output.add((token * num_heads + head) * extent + distance) = bf16::from_f32(logit) };
            }
        }
    }
}

#[kernel(AttentionQueryLogScaling)]
pub fn attention_query_log_scaling(
    query_scales: *mut bf16,
    suffix_length: u32,
    num_q_heads: u32,
    position_offset: u32,
    alpha: f32,
    position_floor: u32,
) {
    for head in 0..num_q_heads {
        for token in 0..suffix_length {
            let scale = unsafe { &mut *query_scales.add((head * suffix_length + token) as usize) };
            *scale = bf16::from_f32(scale.to_f32() * log_scale(position_offset + token, alpha, position_floor));
        }
    }
}
