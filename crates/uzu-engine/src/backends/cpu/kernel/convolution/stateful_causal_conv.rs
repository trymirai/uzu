use half::bf16;
use num_traits::Float;
use uzu_engine_macros::kernel;

use crate::data_type::DataTypeRepr;

#[kernel(StatefulCausalConv)]
#[variants(T, bf16)]
pub fn stateful_causal_conv<T: DataTypeRepr + Float>(
    input: *const T,
    #[optional(has_taps)] taps: Option<*const T>,
    weights: *const f32,
    #[optional(has_biases)] biases: Option<*const f32>,
    tail: *mut f32,
    output: *mut T,
    suffix_length: u32,
    input_row_stride: u32,
    #[optional(has_taps)] taps_row_stride: Option<u32>,
    output_row_stride: u32,
    #[specialize] channels: u32,
    #[specialize] kernel_size: u32,
    #[specialize] has_taps: bool,
    #[specialize]
    #[optional(has_taps)]
    group_size: Option<u32>,
    #[specialize] has_biases: bool,
) {
    let (channels, kernel_size) = (channels as usize, kernel_size as usize);
    let history = kernel_size - 1;
    let context = |index: usize, channel: usize| match index.checked_sub(history) {
        Some(token) => unsafe { *input.add(token * input_row_stride as usize + channel) }.to_f32().unwrap(),
        None => unsafe { *tail.add(index * channels + channel) },
    };
    for token in 0..suffix_length as usize {
        for channel in 0..channels {
            let mut sum = if has_biases {
                unsafe { *biases.unwrap().add(channel) }
            } else {
                0.0
            };
            for tap in 0..kernel_size {
                let mut weight = unsafe { *weights.add(channel * kernel_size + tap) };
                if has_taps {
                    let index = token * taps_row_stride.unwrap() as usize
                        + channel / group_size.unwrap() as usize * kernel_size
                        + tap;
                    weight += unsafe { *taps.unwrap().add(index) }.to_f32().unwrap();
                }
                sum += context(token + tap, channel) * weight;
            }
            unsafe { *output.add(token * output_row_stride as usize + channel) = T::from(sum).unwrap() };
        }
    }
    for channel in 0..channels {
        for row in 0..history {
            let value = context(row + suffix_length as usize, channel);
            unsafe { *tail.add(row * channels + channel) = value };
        }
    }
}
