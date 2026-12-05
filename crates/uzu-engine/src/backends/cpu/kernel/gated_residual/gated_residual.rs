use half::bf16;
use num_traits::Float;
use uzu_engine_macros::kernel;

use crate::{
    backends::{
        common::{
            gpu_types::activation_transform::ActivationTransformOp,
            kernel::activation_transform::MAX_HADAMARD_BLOCK_SIZE,
        },
        cpu::kernel::activation_transform::hadamard_transform,
    },
    data_type::DataTypeRepr,
};

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[kernel(GatedResidualExpand)]
#[variants(T, bf16)]
pub fn gated_residual_expand<T: DataTypeRepr + Float>(
    input: *const T,
    output: *mut T,
    model_dim: u32,
    stream_count: u32,
    length: u32,
) {
    let model_dim = model_dim as usize;
    let row_size = stream_count as usize * model_dim;
    for position in 0..length as usize {
        let row = position / row_size;
        let channel = position % model_dim;
        unsafe { *output.add(position) = *input.add(row * model_dim + channel) };
    }
}

#[kernel(GatedResidualLowRankActivation)]
#[variants(T, bf16)]
pub fn gated_residual_low_rank_activation<T: DataTypeRepr + Float>(
    values: *mut T,
    #[allow(unused)]
    #[optional(sums_partials)]
    partial_sums: Option<*const f32>,
    #[allow(unused)]
    #[optional(sums_partials)]
    partition_count: Option<u32>,
    #[optional(ops == ActivationTransformOp::Quantize || ops == ActivationTransformOp::QuantizeWithGroupSums)]
    #[allow(unused)]
    codes: Option<*mut i8>,
    #[optional(ops == ActivationTransformOp::Quantize || ops == ActivationTransformOp::QuantizeWithGroupSums)]
    #[allow(unused)]
    scales: Option<*mut f32>,
    #[allow(unused)]
    #[optional(ops == ActivationTransformOp::QuantizeWithGroupSums)]
    group_sums: Option<*mut i32>,
    #[allow(unused)]
    #[optional(hadamard_size != 0)]
    hadamard_factors: Option<*const i32>,
    stream_count: u32,
    #[allow(unused)] element_count: u32,
    length: u32,
    #[specialize] ops: ActivationTransformOp,
    #[specialize] hadamard_size: u32,
    #[allow(unused)]
    #[specialize]
    grouped_by_weight_nibble: bool,
    #[allow(unused)]
    #[specialize]
    sum_group_size: u32,
    #[specialize] sums_partials: bool,
) {
    // Fused input preparation runs only where `MatmulKernel::prefers_fused_input_preparation`.
    assert!(ops == ActivationTransformOp::InputRht && hadamard_size == 0 && !sums_partials);
    for position in 0..length as usize {
        unsafe {
            let x = (*values.add(position)).to_f32().unwrap() / stream_count as f32;
            *values.add(position) = T::from(x * sigmoid(x)).unwrap();
        }
    }
}

#[kernel(GatedResidualMix)]
#[variants(T, bf16)]
pub fn gated_residual_mix<T: DataTypeRepr + Float>(
    streams: *const T,
    logits: *const T,
    #[optional(hadamard_size != 0)] rht_factors: Option<*const i32>,
    output: *mut T,
    model_dim: u32,
    stream_count: u32,
    length: u32,
    #[specialize] hadamard_size: u32,
) {
    let model_dim = model_dim as usize;
    let stream_count = stream_count as usize;
    let length = length as usize;
    let row_stride = stream_count * model_dim;
    let mix = |offset| {
        (0..stream_count)
            .map(|stream| {
                let index = offset + stream * model_dim;
                let (logit, value) = unsafe { (*logits.add(index), *streams.add(index)) };
                sigmoid(logit.to_f32().unwrap()) * value.to_f32().unwrap()
            })
            .sum::<f32>()
            / stream_count as f32
    };

    let Some(factors) = rht_factors else {
        for position in 0..length {
            let offset = position / model_dim * row_stride + position % model_dim;
            unsafe { *output.add(position) = T::from(mix(offset)).unwrap() };
        }
        return;
    };

    let hadamard_size = hadamard_size as usize;
    assert!(model_dim > 0 && model_dim.is_multiple_of(hadamard_size));
    assert!(length.is_multiple_of(hadamard_size));
    let mut block = [0.0; MAX_HADAMARD_BLOCK_SIZE as usize];
    let block = &mut block[..hadamard_size];
    for position in (0..length).step_by(hadamard_size) {
        let channel = position % model_dim;
        let offset = position / model_dim * row_stride + channel;
        for (lane, value) in block.iter_mut().enumerate() {
            *value = mix(offset + lane) * unsafe { *factors.add(channel + lane) } as f32;
        }
        hadamard_transform(block);
        for (lane, value) in block.iter().enumerate() {
            unsafe { *output.add(position + lane) = T::from(*value).unwrap() };
        }
    }
}

#[kernel(GatedResidualUpdate)]
#[variants(T, bf16)]
pub fn gated_residual_update<T: DataTypeRepr + Float>(
    streams: *const T,
    injection_logits: *const T,
    update: *const T,
    output: *mut T,
    model_dim: u32,
    stream_count: u32,
    length: u32,
) {
    let model_dim = model_dim as usize;
    for position in 0..length as usize {
        let row_stream = position / model_dim;
        let row = row_stream / stream_count as usize;
        let channel = position % model_dim;
        unsafe {
            let logit = (*injection_logits.add(row_stream)).to_f32().unwrap();
            let weight = 2.0 * sigmoid(logit / stream_count as f32);
            let value = (*streams.add(position)).to_f32().unwrap()
                + weight * (*update.add(row * model_dim + channel)).to_f32().unwrap();
            *output.add(position) = T::from(value).unwrap();
        }
    }
}
