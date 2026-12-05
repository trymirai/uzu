use derive_more::Display;
use uzu_engine_macros::gpu_type;

use crate::backends::{
    common::{BufferMut, GpuBuffer},
    metal::Metal,
};

#[repr(C)]
#[derive(Debug, Display, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MoeMatmul {
    Simd,
    SimdMat8x8x8,
    Mxu16x16x16,
    Mxu8x16x16,
}

impl MoeMatmul {
    pub fn tgm_floats(
        self,
        batch_dim: u32,
        model_dim: u32,
        trellis: bool,
    ) -> u32 {
        let max_rows = match self {
            Self::Mxu16x16x16 | Self::Mxu8x16x16 => 32,
            Self::SimdMat8x8x8 => 16,
            Self::Simd => 4,
        };
        let proj = batch_dim.clamp(4, max_rows) * 64;
        if trellis {
            proj.max((model_dim / 32).min(32) * 32)
        } else {
            proj
        }
    }
}

#[gpu_type]
pub struct MoeScratch<'a, S: GpuBuffer<Backend = Metal>, ExpertIds: BufferMut<Backend = Metal>> {
    #[buffer(atomic, type = f32)]
    pub logits: Option<&'a mut S>,
    #[buffer(atomic, type = f32)]
    pub down_accum: &'a mut S,
    #[buffer(coherent, type = u32)]
    pub routed_work: Option<&'a mut S>,
    #[buffer(coherent, type = u32)]
    pub grouped_pairs: Option<&'a mut S>,
    #[buffer(coherent, type = u32)]
    pub expert_ids: ExpertIds,
    #[buffer(coherent, type = f32)]
    pub expert_scores: &'a mut S,
    #[buffer(coherent, type = bf16)]
    pub hidden_output: &'a mut S,
    #[buffer(coherent, type = bf16)]
    pub rotated_input: Option<&'a mut S>,
    #[buffer(coherent, type = f32)]
    pub rotated_input_sums: Option<&'a mut S>,
    #[buffer(coherent, type = f32)]
    pub hidden_sums: Option<&'a mut S>,
}
