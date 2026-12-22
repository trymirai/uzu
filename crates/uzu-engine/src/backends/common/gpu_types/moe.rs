use bytemuck::{Pod, Zeroable};
use uzu_engine_macros::gpu_type;

use crate::backends::common::Backend;

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, Pod, Zeroable)]
pub struct MoeTailBitingExpert {
    pub code_offset_words: u32,
    pub bits: u32,
    pub center: f32,
    pub code_scale: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MoeExpertFormat {
    MiraiM,
    MiraiS,
    Nvfp4,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MoeRoutingMode {
    Softmax,
    Sigmoid,
    SigmoidBiasGating,
    SigmoidBiasWeights,
    SigmoidBiasBoth,
}

#[gpu_type]
pub struct MoeWeights<'a, B: Backend> {
    #[buffer(type = bf16)]
    pub router_weights: &'a B::GlobalGpuBuffer,
    #[buffer(type = bf16)]
    pub router_bias: Option<&'a B::GlobalGpuBuffer>,
    #[buffer(type = f32)]
    pub expert_bias: Option<&'a B::GlobalGpuBuffer>,
    #[buffer(type = bf16)]
    pub gate_weights: Option<&'a B::GlobalGpuBuffer>,
    #[buffer(type = u8)]
    pub routed_up_weights: &'a B::GlobalGpuBuffer,
    #[buffer(type = u8)]
    pub routed_up_scales: &'a B::GlobalGpuBuffer,
    #[buffer(type = u8)]
    pub routed_up_zero_points: Option<&'a B::GlobalGpuBuffer>,
    #[buffer(type = f32)]
    pub routed_up_global_scales: Option<&'a B::GlobalGpuBuffer>,
    #[buffer(type = u8)]
    pub routed_down_weights: &'a B::GlobalGpuBuffer,
    #[buffer(type = u8)]
    pub routed_down_scales: &'a B::GlobalGpuBuffer,
    #[buffer(type = u8)]
    pub routed_down_zero_points: Option<&'a B::GlobalGpuBuffer>,
    #[buffer(type = f32)]
    pub routed_down_global_scales: Option<&'a B::GlobalGpuBuffer>,
    #[buffer(type = u8)]
    pub shared_up_weights: Option<&'a B::GlobalGpuBuffer>,
    #[buffer(type = u8)]
    pub shared_up_scales: Option<&'a B::GlobalGpuBuffer>,
    #[buffer(type = u8)]
    pub shared_up_zero_points: Option<&'a B::GlobalGpuBuffer>,
    #[buffer(type = f32)]
    pub shared_up_global_scales: Option<&'a B::GlobalGpuBuffer>,
    #[buffer(type = u8)]
    pub shared_down_weights: Option<&'a B::GlobalGpuBuffer>,
    #[buffer(type = u8)]
    pub shared_down_scales: Option<&'a B::GlobalGpuBuffer>,
    #[buffer(type = u8)]
    pub shared_down_zero_points: Option<&'a B::GlobalGpuBuffer>,
    #[buffer(type = f32)]
    pub shared_down_global_scales: Option<&'a B::GlobalGpuBuffer>,
    #[buffer(type = u32)]
    pub up_input_signs: Option<&'a B::GlobalGpuBuffer>,
    #[buffer(type = u32)]
    pub up_output_signs: Option<&'a B::GlobalGpuBuffer>,
    #[buffer(type = u32)]
    pub down_input_signs: Option<&'a B::GlobalGpuBuffer>,
    #[buffer(type = u32)]
    pub down_output_signs: Option<&'a B::GlobalGpuBuffer>,
}

impl<B: Backend> Copy for MoeWeights<'_, B> {}

impl<B: Backend> Clone for MoeWeights<'_, B> {
    fn clone(&self) -> Self {
        *self
    }
}
