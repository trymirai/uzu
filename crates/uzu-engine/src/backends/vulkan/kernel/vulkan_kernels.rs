use crate::backends::{
    common::{
        Kernels,
        kernel::{Unsupported, tree_verify_blocks::TreeVerifyBlocks},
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

impl Kernels for VulkanKernels {
    type Backend = Vulkan;

    autogen_kernels!();
    type AttentionKernel = VkAttentionKernel;
    type IndexerKernel = VkIndexerKernel;
    type DeltaNetChunkedPrefill = VkDeltaNetChunkedPrefill;
    type DeltaNetTreeVerify = TreeVerifyBlocks<Vulkan>;
    type DeltaNetUpdateKernel = VkDeltaNetUpdateKernel;
    type LinearizeChainKernel = VkLinearizeChain;
    type LinearizeTreeKernel = VkLinearizeTree;
    type MatmulKernel = VkMatmulKernel;
    type TailBitingTrellisKernel = Unsupported<Vulkan>;
    type MoeKernel = VkMoeKernel;
    type RadixTopKSmall = VkRadixTopKSmall;
}
