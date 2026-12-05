use crate::backends::{
    common::{
        Backend, BufferMut, BufferRef, CommandBuffer, Kernels,
        gpu_types::gated_residual::GatedResidualReadWeights,
        kernel::{Unsupported, gated_residual::GatedResidualReadKernel},
    },
    cpu::{Cpu, context::CpuContext, error::CpuError},
};

mod activation;
pub(crate) mod activation_transform;
mod attention;
mod attention_residual;
mod confidence_head;
mod convolution;
mod embedding;
mod gated_act_mul;
mod gated_residual;
mod gdn;
mod linearize_tree;
mod logit_transform;
mod matmul;
mod moe;
mod ngram_injection;
mod normalization;
mod pooling;
mod radix_top_k_small;
mod sampling;
mod short_conv;
mod tensor_add_bias;
mod tensor_add_scale;
mod vision;
mod weaver;

include!(concat!(env!("OUT_DIR"), "/cpu.rs"));

pub struct CpuKernels;

impl Kernels for CpuKernels {
    type Backend = Cpu;

    autogen_kernels!();
    type AttentionKernel = attention::AttentionCpuKernel;
    type IndexerKernel = Unsupported<Cpu>;
    type DeltaNetChunkedPrefill = Unsupported<Cpu>;
    type DeltaNetTreeVerify = Unsupported<Cpu>;
    type MatmulKernel = matmul::MatmulCpuKernel;
    type GatedResidualReadKernel = Unsupported<Cpu>;
    type MoeKernel = moe::CpuMoeKernel;
    type RadixTopKSmall = radix_top_k_small::CpuRadixTopKSmall;
}

impl GatedResidualReadKernel for Unsupported<Cpu> {
    type Backend = Cpu;

    fn supported(
        _context: &CpuContext,
        _model_dim: u32,
        _stream_count: u32,
        _low_rank_dim: u32,
    ) -> Result<bool, CpuError> {
        Ok(false)
    }

    fn new(
        _context: &CpuContext,
        _model_dim: u32,
        _stream_count: u32,
        _low_rank_dim: u32,
        _has_injection: bool,
        _has_mix_rht: bool,
        _epsilon: f32,
        _scale_offset: f32,
    ) -> Result<Self, CpuError> {
        Err(CpuError::NotSupported)
    }

    fn encode(
        &self,
        _stream: impl BufferRef<Backend = Cpu>,
        _weights: GatedResidualReadWeights<'_, Cpu>,
        _mixed_output: impl BufferMut<Backend = Cpu>,
        _injection_output: Option<impl BufferMut<Backend = Cpu>>,
        _row_offset: u32,
        _row_count: u32,
        _command_buffer: &mut <<Cpu as Backend>::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<(), CpuError> {
        unreachable!()
    }
}
