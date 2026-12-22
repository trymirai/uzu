use crate::backends::{
    common::{
        Backend, BufferMut, BufferRef, Kernels,
        gpu_types::gated_residual::{GatedResidualReadWeights, GatedResidualWeightsFormat},
        kernel::{
            Unsupported,
            gated_residual::{GatedResidualPendingWrite, GatedResidualReadKernel},
            tree_verify_blocks::TreeVerifyBlocks,
            unified_sampling::UnifiedSamplingKernels,
        },
    },
    vulkan::{
        Error, VkCommandBufferEncoding, VkContext, Vulkan,
        kernel::{
            VkAttentionKernel, VkDeltaNetChunkedPrefill, VkDeltaNetUpdateKernel, VkIndexerKernel, VkLinearizeChain,
            VkLinearizeTree, VkMatmulKernel, VkMoeKernel, VkRadixTopKSmall,
        },
    },
};

include!(concat!(env!("OUT_DIR"), "/vulkan.rs"));

pub struct VulkanKernels;

impl Kernels<Vulkan> for VulkanKernels {
    autogen_kernels!();
    type AttentionKernel = VkAttentionKernel;
    type IndexerKernel = VkIndexerKernel;
    type DeltaNetChunkedPrefill = VkDeltaNetChunkedPrefill;
    type DeltaNetTreeVerify = TreeVerifyBlocks<Vulkan>;
    type DeltaNetUpdateKernel = VkDeltaNetUpdateKernel;
    type GatedResidualReadKernel = Unsupported<Vulkan>;
    type LinearizeChainKernel = VkLinearizeChain;
    type LinearizeTreeKernel = VkLinearizeTree;
    type MatmulKernel = VkMatmulKernel;
    type MoeKernel = VkMoeKernel;
    type RadixTopKSmall = VkRadixTopKSmall;
    type UnifiedSampling = UnifiedSamplingKernels<Vulkan>;
}

impl GatedResidualReadKernel<Vulkan> for Unsupported<Vulkan> {
    fn new(
        _context: &VkContext,
        _model_dim: u32,
        _stream_count: u32,
        _low_rank_dim: u32,
        _norm_epsilon: f32,
        _norm_scale_offset: f32,
        _has_write_gate: bool,
        _has_output_rht: bool,
        _weights_format: GatedResidualWeightsFormat,
    ) -> Result<Self, Error> {
        Err(Error::NotSupported)
    }

    fn encode(
        &self,
        _stream: impl BufferMut<Vulkan>,
        _pending_write: Option<GatedResidualPendingWrite<impl BufferRef<Vulkan>, impl BufferRef<Vulkan>>>,
        _batch_dim: u32,
        _weights: GatedResidualReadWeights<'_, Vulkan>,
        _output: &mut <Vulkan as Backend>::ScratchBuffer,
        _write_gates: Option<&mut <Vulkan as Backend>::ScratchBuffer>,
        _command_buffer: &mut VkCommandBufferEncoding,
    ) -> Result<(), Error> {
        unreachable!()
    }
}
