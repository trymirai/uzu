use crate::backends::{
    common::{
        Backend, BufferMut, BufferRef, CommandBuffer, Kernels,
        gpu_types::{
            gated_residual::GatedResidualReadWeights,
            moe::{MoeExpertFormat, MoeRoutingMode, MoeWeights},
        },
        kernel::{
            Unsupported,
            gated_residual::GatedResidualReadKernel,
            moe::{MoeExpertActivation, MoeKernel},
            tree_verify_blocks::TreeVerifyBlocks,
        },
    },
    vulkan::{
        Error, VkContext, Vulkan,
        kernel::{
            VkAttentionKernel, VkDeltaNetChunkedPrefill, VkDeltaNetUpdateKernel, VkLinearizeChain, VkLinearizeTree,
            VkMatmulKernel, VkRadixTopKSmall,
        },
    },
};

include!(concat!(env!("OUT_DIR"), "/vulkan.rs"));

pub struct VulkanKernels;

impl Kernels for VulkanKernels {
    type Backend = Vulkan;

    autogen_kernels!();
    type AttentionKernel = VkAttentionKernel;
    type IndexerKernel = Unsupported<Vulkan>;
    type DeltaNetChunkedPrefill = VkDeltaNetChunkedPrefill;
    type DeltaNetTreeVerify = TreeVerifyBlocks<Vulkan>;
    type DeltaNetUpdateKernel = VkDeltaNetUpdateKernel;
    type LinearizeChainKernel = VkLinearizeChain;
    type LinearizeTreeKernel = VkLinearizeTree;
    type MatmulKernel = VkMatmulKernel;
    type GatedResidualReadKernel = Unsupported<Vulkan>;
    type MoeKernel = Unsupported<Vulkan>;
    type RadixTopKSmall = VkRadixTopKSmall;
}

impl GatedResidualReadKernel for Unsupported<Vulkan> {
    type Backend = Vulkan;

    fn supported(
        _context: &VkContext,
        _model_dim: u32,
        _stream_count: u32,
        _low_rank_dim: u32,
    ) -> Result<bool, Error> {
        Ok(false)
    }

    fn new(
        _context: &VkContext,
        _model_dim: u32,
        _stream_count: u32,
        _low_rank_dim: u32,
        _has_injection: bool,
        _has_mix_rht: bool,
        _epsilon: f32,
        _scale_offset: f32,
    ) -> Result<Self, Error> {
        Err(Error::NotSupported)
    }

    fn encode(
        &self,
        _stream: impl BufferRef<Backend = Vulkan>,
        _weights: GatedResidualReadWeights<'_, Vulkan>,
        _mixed_output: impl BufferMut<Backend = Vulkan>,
        _injection_output: Option<impl BufferMut<Backend = Vulkan>>,
        _row_offset: u32,
        _row_count: u32,
        _command_buffer: &mut <<Vulkan as Backend>::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<(), Error> {
        unreachable!()
    }
}

impl MoeKernel for Unsupported<Vulkan> {
    type Backend = Vulkan;

    fn new(
        _context: &VkContext,
        _model_dim: u32,
        _hidden_dim: u32,
        _num_shared_experts: u32,
        _num_routed_total_experts: u32,
        _num_routed_active_experts: u32,
        _has_shared_gate: bool,
        _has_router_bias: bool,
        _routing_mode: MoeRoutingMode,
        _weight_scale: f32,
        _activation: MoeExpertActivation,
        _expert_format: MoeExpertFormat,
    ) -> Result<Self, Error> {
        Err(Error::NotSupported)
    }

    fn encode(
        &self,
        _input: &<Vulkan as Backend>::ScratchBuffer,
        _weights: MoeWeights<'_, Vulkan>,
        _output: &mut <Vulkan as Backend>::ScratchBuffer,
        _batch_dim: u32,
        _command_buffer: &mut <<Vulkan as Backend>::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<(), Error> {
        unreachable!()
    }
}
