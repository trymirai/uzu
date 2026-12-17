use half::bf16;
use num_traits::Float;
use uzu_engine_macros::kernel;

use crate::{backends::common::gpu_types::trie::TrieNode, data_type::DataTypeRepr};

#[kernel(StatefulCausalConv)]
#[variants(T, bf16)]
pub fn stateful_causal_conv<T: DataTypeRepr + Float>(
    input: *const T,
    #[optional(has_taps)] taps: Option<*const T>,
    weights: *const f32,
    #[optional(has_biases)] biases: Option<*const f32>,
    tail: *mut f32,
    #[optional(has_trie)] trie: Option<*const TrieNode>,
    #[optional(has_trie)] node_states: Option<*mut f32>,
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
    #[specialize] has_trie: bool,
) {
    let (channels, kernel_size) = (channels as usize, kernel_size as usize);
    let history = kernel_size - 1;
    let path = |token: usize| -> Vec<usize> {
        let Some(trie) = trie else {
            return (0..=token).collect();
        };
        let mut path = Vec::new();
        let mut node = token as i32;
        while node >= 0 {
            path.push(node as usize);
            node = unsafe { (*trie.add(node as usize)).parent };
        }
        path.reverse();
        path
    };
    let window = |token: usize, channel: usize| -> Vec<f32> {
        let sequence: Vec<f32> = (0..history)
            .map(|row| unsafe { *tail.add(row * channels + channel) })
            .chain(
                path(token)
                    .into_iter()
                    .map(|row| unsafe { *input.add(row * input_row_stride as usize + channel) }.to_f32().unwrap()),
            )
            .collect();
        sequence[sequence.len() - kernel_size..].to_vec()
    };
    for token in 0..suffix_length as usize {
        for channel in 0..channels {
            let window = window(token, channel);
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
                sum += window[tap] * weight;
            }
            unsafe { *output.add(token * output_row_stride as usize + channel) = T::from(sum).unwrap() };
            if let Some(node_states) = node_states {
                for row in 0..history {
                    unsafe { *node_states.add((token * history + row) * channels + channel) = window[row + 1] };
                }
            }
        }
    }
    if !has_trie {
        let last_windows: Vec<Vec<f32>> =
            (0..channels).map(|channel| window(suffix_length as usize - 1, channel)).collect();
        for (channel, last_window) in last_windows.iter().enumerate() {
            for row in 0..history {
                unsafe { *tail.add(row * channels + channel) = last_window[row + 1] };
            }
        }
    }
}
