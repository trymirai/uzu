use half::bf16;
use num_traits::Float;
use uzu_engine_macros::kernel;

use crate::data_type::DataTypeRepr;

#[kernel(StatefulCausalConv)]
#[variants(T, f32, bf16)]
pub fn stateful_causal_conv<T: DataTypeRepr + Float>(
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

#[kernel(StatefulCausalConvAdvance)]
#[variants(T, f32, bf16)]
pub fn stateful_causal_conv_advance<T: DataTypeRepr + Float>(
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
