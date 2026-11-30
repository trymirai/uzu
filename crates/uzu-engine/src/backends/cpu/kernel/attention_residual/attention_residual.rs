use half::{bf16, f16};
use num_traits::Float;
use uzu_engine_macros::kernel;

use crate::data_type::DataTypeRepr;

#[kernel(AttnResRead)]
#[variants(SourceT, f32, f16, bf16)]
#[variants(OutputT, f32, f16, bf16)]
pub fn attn_res_read<SourceT: DataTypeRepr + Float, OutputT: DataTypeRepr + Float>(
    sources: *const SourceT,
    queries: *const f32,
    output: *mut OutputT,
    source_row_count: u32,
    row_offset: u32,
    row_count: u32,
    source_count: u32,
    model_dim: u32,
    epsilon: f32,
    #[specialize] query_count: u32,
) {
    let model_dim = model_dim as usize;
    let source_count = source_count as usize;
    let query_count = query_count as usize;
    let source_stride = source_row_count as usize * model_dim;

    let mut scales = vec![0.0f32; source_count];
    let mut weights = vec![0.0f32; query_count * source_count];
    for row in 0..row_count as usize {
        let row_sources = unsafe { sources.add((row_offset as usize + row) * model_dim) };
        let value = |source: usize, channel: usize| unsafe {
            (*row_sources.add(source * source_stride + channel)).to_f32().unwrap()
        };

        for source in 0..source_count {
            let sum_of_squares: f32 = (0..model_dim).map(|channel| value(source, channel).powi(2)).sum();
            scales[source] = (sum_of_squares / model_dim as f32 + epsilon).sqrt().recip();
            for query in 0..query_count {
                let dot: f32 = (0..model_dim)
                    .map(|channel| value(source, channel) * unsafe { *queries.add(query * model_dim + channel) })
                    .sum();
                weights[query * source_count + source] = dot * scales[source];
            }
        }

        for query_weights in weights.chunks_mut(source_count) {
            let maximum = query_weights.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            query_weights.iter_mut().for_each(|weight| *weight = (*weight - maximum).exp());
            let total: f32 = query_weights.iter().sum();
            // Folding the RMS scale into the weight lets the mix read the raw sources.
            for (weight, scale) in query_weights.iter_mut().zip(&scales) {
                *weight *= scale / total;
            }
        }

        for query in 0..query_count {
            for channel in 0..model_dim {
                let mixed: f32 = (0..source_count)
                    .map(|source| weights[query * source_count + source] * value(source, channel))
                    .sum();
                let index = (query * row_count as usize + row) * model_dim + channel;
                unsafe { *output.add(index) = OutputT::from(mixed).unwrap() };
            }
        }
    }
}

#[kernel(AttnResMessageGate)]
#[variants(ReadT, f32, f16, bf16)]
#[variants(T, f32, f16, bf16)]
pub fn attn_res_message_gate<ReadT: DataTypeRepr + Float, T: DataTypeRepr + Float>(
    input: *const ReadT,
    message: *const ReadT,
    input_low_rank: *const T,
    message_low_rank: *const T,
    forget_gain: *const f32,
    output: *mut T,
    row_count: u32,
    model_dim: u32,
    rank: u32,
    input_low_rank_stride: u32,
) {
    let model_dim = model_dim as usize;
    let rank = rank as usize;
    for position in 0..row_count as usize * model_dim {
        let row = position / model_dim;
        let channel = position % model_dim;
        let (mut forget, mut gain) = (0.0f32, 0.0f32);
        for index in 0..rank {
            unsafe {
                let low_rank = (*input_low_rank.add(row * input_low_rank_stride as usize + index)).to_f32().unwrap()
                    + (*message_low_rank.add(row * rank + index)).to_f32().unwrap();
                forget += *forget_gain.add(channel * rank + index) * low_rank;
                gain += *forget_gain.add((model_dim + channel) * rank + index) * low_rank;
            }
        }
        unsafe {
            let input = (*input.add(position)).to_f32().unwrap();
            let message = (*message.add(position)).to_f32().unwrap();
            *output.add(position) = T::from((1.0 - forget.tanh()) * input + gain.tanh() * message).unwrap();
        }
    }
}
