use crate::backends::{
    common::{
        Kernels,
        kernel::{tree_verify_blocks::TreeVerifyBlocks, unified_sampling::UnifiedSamplingKernels},
    },
    vulkan::{
        Vulkan,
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
    type LinearizeChainKernel = VkLinearizeChain;
    type LinearizeTreeKernel = VkLinearizeTree;
    type MatmulKernel = VkMatmulKernel;
    type MoeKernel = VkMoeKernel;
    type RadixTopKSmall = VkRadixTopKSmall;
    type UnifiedSampling = UnifiedSamplingKernels<Vulkan>;
}
