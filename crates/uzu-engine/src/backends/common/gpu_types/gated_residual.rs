use derive_more::Display;
use uzu_engine_macros::gpu_type;

use crate::backends::common::Backend;

#[repr(C)]
#[derive(Debug, Display, Clone, Copy, PartialEq, Eq)]
pub enum GatedResidualWeightsFormat {
    Bf16,
    Int8H32,
}

#[gpu_type]
pub struct GatedResidualReadWeights<'a, B: Backend> {
    /// [stream_count, model_dim]
    #[buffer(type = f32)]
    pub norm_scales: &'a B::GlobalGpuBuffer,
    /// [low_rank_dim, (stream_count * model_dim)] (bf16 or u8)
    #[buffer(type = void)]
    pub down_weights: &'a B::GlobalGpuBuffer,
    /// [(stream_count * model_dim / group_size), low_rank_dim]
    #[buffer(type = bf16)]
    pub down_scales: Option<&'a B::GlobalGpuBuffer>,
    /// [(stream_count * model_dim / 32)] (bitpacked signs)
    #[buffer(type = u32)]
    pub down_input_signs: Option<&'a B::GlobalGpuBuffer>,
    /// [(low_rank_dim / 32)] (bitpacked signs)
    #[buffer(type = u32)]
    pub down_output_signs: Option<&'a B::GlobalGpuBuffer>,
    /// [(stream_count * model_dim), low_rank_dim] (bf16 or u8)
    #[buffer(type = void)]
    pub up_weights: &'a B::GlobalGpuBuffer,
    /// [(low_rank_dim / group_size), (stream_count * model_dim)]
    #[buffer(type = bf16)]
    pub up_scales: Option<&'a B::GlobalGpuBuffer>,
    /// [(low_rank_dim / 32)] (bitpacked signs)
    #[buffer(type = u32)]
    pub up_input_signs: Option<&'a B::GlobalGpuBuffer>,
    /// [(stream_count * model_dim / 32)] (bitpacked signs)
    #[buffer(type = u32)]
    pub up_output_signs: Option<&'a B::GlobalGpuBuffer>,
    /// [stream_count, (stream_count * model_dim)]
    #[buffer(type = bf16)]
    pub write_weights: Option<&'a B::GlobalGpuBuffer>,
    /// [(model_dim / 32)] (bitpacked signs)
    #[buffer(type = u32)]
    pub output_rht_signs: Option<&'a B::GlobalGpuBuffer>,
}

impl<B: Backend> Copy for GatedResidualReadWeights<'_, B> {}

impl<B: Backend> Clone for GatedResidualReadWeights<'_, B> {
    fn clone(&self) -> Self {
        *self
    }
}
