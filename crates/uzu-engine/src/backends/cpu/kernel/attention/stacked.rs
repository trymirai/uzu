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

#[kernel(AttentionKeyValueConv)]
#[variants(T, f32, bf16)]
pub fn attention_key_value_conv<T: DataTypeRepr + Float>(
    input: *const T,
    #[optional(has_taps)] taps: Option<*const T>,
    weights: *const f32,
    #[optional(has_biases)] biases: Option<*const f32>,
    #[optional(has_state)] tail: Option<*const f32>,
    output: *mut T,
    suffix_length: u32,
    input_row_stride: u32,
    #[optional(has_taps)] taps_row_stride: Option<u32>,
    output_row_stride: u32,
    #[specialize] channels: u32,
    #[specialize] kernel_size: u32,
    #[specialize] group_size: u32,
    #[specialize] has_taps: bool,
    #[specialize] has_biases: bool,
    #[specialize] has_state: bool,
) {
    let (channels, kernel_size, group_size) = (channels as usize, kernel_size as usize, group_size as usize);
    let history = kernel_size - 1;
    let input_at = |token: usize, channel: usize| unsafe {
        (*input.add(token * input_row_stride as usize + channel)).to_f32().unwrap()
    };
    for token in 0..suffix_length as usize {
        for channel in 0..channels {
            let mut sum = if has_biases {
                unsafe { *biases.unwrap().add(channel) }
            } else {
                0.0
            };
            for tap in 0..kernel_size {
                // Tap `kernel_size - 1` is the current token; earlier taps reach into the tail.
                let value = match (token + tap).checked_sub(history) {
                    Some(source) => input_at(source, channel),
                    None if has_state => unsafe { *tail.unwrap().add((token + tap) * channels + channel) },
                    None => 0.0,
                };
                let mut weight = unsafe { *weights.add(channel * kernel_size + tap) };
                if has_taps {
                    let index = token * taps_row_stride.unwrap() as usize + channel / group_size * kernel_size + tap;
                    weight += unsafe { *taps.unwrap().add(index) }.to_f32().unwrap();
                }
                sum += value * weight;
            }
            unsafe { *output.add(token * output_row_stride as usize + channel) = T::from(sum).unwrap() };
        }
    }
}

#[kernel(AttentionKeyValueConvAdvance)]
#[variants(T, f32, bf16)]
pub fn attention_key_value_conv_advance<T: DataTypeRepr + Float>(
    tail: *mut f32,
    input: *const T,
    suffix_length: u32,
    input_row_stride: u32,
    #[specialize] channels: u32,
    #[specialize] kernel_size: u32,
) {
    let (channels, history, suffix) = (channels as usize, kernel_size as usize - 1, suffix_length as usize);
    for channel in 0..channels {
        // Row `row` of the new tail is row `row + suffix` of the old tail followed by the suffix. Ascending rows
        // only read rows at or after the one they write, so the shift is safe in place.
        for row in 0..history {
            let source = row + suffix;
            let value = if source < history {
                unsafe { *tail.add(source * channels + channel) }
            } else {
                unsafe { *input.add((source - history) * input_row_stride as usize + channel) }.to_f32().unwrap()
            };
            unsafe { *tail.add(row * channels + channel) = value };
        }
    }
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
