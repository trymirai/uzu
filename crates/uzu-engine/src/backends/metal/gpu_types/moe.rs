use uzu_engine_macros::gpu_type;

use crate::backends::{
    common::{BufferMut, GpuBuffer, gpu_types::moe::MoeExpertFormat},
    metal::{Metal, gpu_types::matmul::MetalMatmul},
};

impl MetalMatmul {
    pub fn moe_chunk_size(
        self,
        format: MoeExpertFormat,
    ) -> u32 {
        if self.is_mxu() {
            32
        } else if format == MoeExpertFormat::MiraiS {
            16
        } else {
            8
        }
    }

    pub fn moe_tgm_floats(
        self,
        batch_dim: u32,
        format: MoeExpertFormat,
    ) -> u32 {
        let stride = if format == MoeExpertFormat::MiraiS {
            128
        } else {
            64
        };
        batch_dim.clamp(4, self.moe_chunk_size(format)) * stride
    }
}

#[gpu_type]
pub struct MoeScratch<'a, S: GpuBuffer<Metal>, ExpertIds: BufferMut<Metal>> {
    /// One row of logits per router split and token.
    #[buffer(coherent, type = f32)]
    pub logits: &'a mut S,
    /// One projection per (token, slot). The weighted sum is computed in FP32.
    #[buffer(coherent, type = bf16)]
    pub contributions: &'a mut S,
    /// One batch-sized row of (token, slot) pairs per routed expert, then the active expert IDs.
    #[buffer(coherent, type = u32)]
    pub routes: &'a mut S,
    #[buffer(coherent, type = u32)]
    pub expert_ids: ExpertIds,
    #[buffer(coherent, type = f32)]
    pub expert_scores: &'a mut S,
    /// [batch, active experts, hidden dim] INT8 for MiraiS on MXU, BF16 otherwise.
    #[buffer(coherent, type = void)]
    pub hidden_output: &'a mut S,
    #[buffer(coherent, type = u8)]
    pub rotated_input: Option<&'a mut S>,
    #[buffer(coherent, type = f32)]
    pub input_scales: Option<&'a mut S>,
    #[buffer(coherent, type = f32)]
    pub hidden_scales: Option<&'a mut S>,
    #[buffer(coherent, type = bf16)]
    pub up_gate_tmp: Option<&'a mut S>,
}
