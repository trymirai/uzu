use derive_more::Display;
use uzu_engine_macros::gpu_type;

use crate::backends::{common::GpuBuffer, metal::Metal};

#[repr(C)]
#[derive(Debug, Display, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GatedResidualBatchTier {
    Le8,
    Le16,
    Le32,
}

#[gpu_type]
pub struct GatedResidualReadScratch<'a, S: GpuBuffer<Metal>> {
    /// [batch_dim, stream_count, model_dim] unrotated normalized stream (bf16)
    #[buffer(coherent, type = bf16)]
    pub xn: &'a mut S,
    /// [batch_dim, stream_count, model_dim] input-rotated stream for W_down (int8 on MXU Int8H32, bf16 on Simd)
    #[buffer(coherent, type = void)]
    pub xn_rot: Option<&'a mut S>,
    /// [batch_dim, (stream_count * model_dim / 64)] per-G64 activation scales for W_down (f32, MXU Int8H32 only)
    #[buffer(coherent, type = f32)]
    pub xn_rot_scales: Option<&'a mut S>,
    /// [batch_dim, low_rank_dim] post-SiLU (+ up input RHT) hidden state (int8 on MXU Int8H32, bf16 otherwise)
    #[buffer(coherent, type = void)]
    pub hidden: &'a mut S,
    /// [batch_dim, low_rank_dim / 32] per-H32 activation scales for W_up (f32, MXU Int8H32 only)
    #[buffer(coherent, type = f32)]
    pub hidden_scales: Option<&'a mut S>,
    /// [low_rank_dim / 32, batch_dim, down_k_splits, 32] W_down deterministic K-split partials (f32)
    #[buffer(coherent, type = f32)]
    pub down_partials: Option<&'a mut S>,
    /// [write_k_splits, batch_dim, stream_count] W_write deterministic K-split partials (f32)
    #[buffer(coherent, type = f32)]
    pub write_partials: Option<&'a mut S>,
}
