use crate::backends::{
    common::{
        Kernels,
        kernel::{Unsupported, unified_sampling::UnifiedSamplingKernels},
    },
    cpu::Cpu,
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
mod tap_mix;
mod tensor_add_bias;
mod tensor_add_scale;
mod trellis_tail_biting;
mod vision;
mod weaver;

include!(concat!(env!("OUT_DIR"), "/cpu.rs"));

pub struct CpuKernels;

impl Kernels<Cpu> for CpuKernels {
    autogen_kernels!();
    type AttentionKernel = attention::AttentionCpuKernel;
    type IndexerKernel = Unsupported<Cpu>;
    type DeltaNetChunkedPrefill = Unsupported<Cpu>;
    type DeltaNetTreeVerify = Unsupported<Cpu>;
    type MatmulKernel = matmul::MatmulCpuKernel;
    type GatedResidualReadKernel = gated_residual::gated_residual_read::CpuGatedResidualReadKernel;
    type MoeKernel = moe::CpuMoeKernel;
    type RadixTopKSmall = radix_top_k_small::CpuRadixTopKSmall;
    type UnifiedSampling = UnifiedSamplingKernels<Cpu>;
}
