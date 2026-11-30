use half::bf16;
use num_traits::Float;
use uzu_engine_macros::kernel;

use crate::data_type::DataTypeRepr;

#[kernel(AttentionKeyValueConv)]
#[variants(T, f32, bf16)]
#[allow(unused_variables)]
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
    todo!("attention key/value convolution")
}

#[kernel(AttentionKeyValueConvAdvance)]
#[variants(T, f32, bf16)]
#[allow(unused_variables)]
pub fn attention_key_value_conv_advance<T: DataTypeRepr + Float>(
    tail: *mut f32,
    input: *const T,
    suffix_length: u32,
    input_row_stride: u32,
    #[specialize] channels: u32,
    #[specialize] kernel_size: u32,
) {
    todo!("attention key/value convolution accept")
}

#[kernel(AttentionRelativeStates)]
#[variants(T, f32, bf16)]
#[allow(unused_variables)]
pub fn attention_relative_states<T: DataTypeRepr + Float>(
    input: *const T,
    output: *mut f32,
    suffix_length: u32,
    input_row_stride: u32,
    clip_threshold: f32,
    clip_epsilon: f32,
    #[optional(has_log_scaling)] position_offset: Option<u32>,
    #[optional(has_log_scaling)] log_scaling_alpha: Option<f32>,
    #[optional(has_log_scaling)] log_scaling_position_floor: Option<u32>,
    #[specialize] num_heads: u32,
    #[specialize] num_channels: u32,
    #[specialize] has_log_scaling: bool,
) {
    todo!("attention relative states")
}

#[kernel(AttentionQueryLogScaling)]
#[allow(unused_variables)]
pub fn attention_query_log_scaling(
    query_scales: *mut bf16,
    suffix_length: u32,
    num_q_heads: u32,
    position_offset: u32,
    alpha: f32,
    position_floor: u32,
) {
    todo!("attention query log scaling")
}
