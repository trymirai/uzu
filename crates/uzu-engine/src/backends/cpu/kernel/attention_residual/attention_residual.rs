use half::{bf16, f16};
use num_traits::Float;
use uzu_engine_macros::kernel;

use crate::data_type::DataTypeRepr;

#[kernel(AttnResRead)]
#[variants(SourceT, f32, f16, bf16)]
#[variants(OutputT, f32, f16, bf16)]
#[allow(unused_variables)]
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
    todo!("attention residual read")
}

#[kernel(AttnResMessageGate)]
#[variants(ReadT, f32, f16, bf16)]
#[variants(T, f32, f16, bf16)]
#[allow(unused_variables)]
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
    todo!("attention residual message gate")
}
