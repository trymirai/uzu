//! Vulkan does not require `shaderInt64`, so these wrappers split `prng_seed` into two `u32` words
//! and drop the unused `stack` buffer from `LinearizeTree`.

use crate::backends::{
    common::{
        BufferMut, BufferRef,
        kernel::{LinearizeChainKernel, LinearizeTreeKernel},
    },
    vulkan::{
        Error, VkCommandBufferEncoding, VkContext, Vulkan,
        kernel::{LinearizeChainVulkanKernel, LinearizeTreeVulkanKernel},
    },
};

pub struct VkLinearizeChain(LinearizeChainVulkanKernel);

impl LinearizeChainKernel for VkLinearizeChain {
    type Backend = Vulkan;

    fn new(
        context: &VkContext,
        with_seeds: bool,
    ) -> Result<Self, Error> {
        LinearizeChainVulkanKernel::new(context, with_seeds).map(Self)
    }

    fn encode(
        &self,
        sampled: impl BufferRef<Backend = Vulkan>,
        target_output_token: impl BufferRef<Backend = Vulkan>,
        nodes: impl BufferMut<Backend = Vulkan>,
        token_ids: impl BufferMut<Backend = Vulkan>,
        seeds: Option<impl BufferMut<Backend = Vulkan>>,
        chain_length: u32,
        budget: u32,
        prng_seed: u64,
        root_position: u32,
        command_buffer: &mut VkCommandBufferEncoding,
    ) {
        self.0.encode(
            sampled,
            target_output_token,
            nodes,
            token_ids,
            seeds,
            chain_length,
            budget,
            prng_seed as u32,
            (prng_seed >> 32) as u32,
            root_position,
            command_buffer,
        );
    }
}

pub struct VkLinearizeTree(LinearizeTreeVulkanKernel);

impl LinearizeTreeKernel for VkLinearizeTree {
    type Backend = Vulkan;

    fn new(
        context: &VkContext,
        with_seeds: bool,
        with_node_weights: bool,
        _slots_per_thread: u32,
    ) -> Result<Self, Error> {
        // Node weights (for the tree expert rule) are written by the Metal and CPU kernels only.
        assert!(!with_node_weights, "the Vulkan tree linearization does not write node weights");
        LinearizeTreeVulkanKernel::new(context, with_seeds).map(Self)
    }

    fn encode(
        &self,
        packed_tree: impl BufferRef<Backend = Vulkan>,
        frontier: impl BufferRef<Backend = Vulkan>,
        nodes: impl BufferMut<Backend = Vulkan>,
        token_ids: impl BufferMut<Backend = Vulkan>,
        seeds: Option<impl BufferMut<Backend = Vulkan>>,
        _node_weights: Option<impl BufferMut<Backend = Vulkan>>,
        _stack: impl BufferMut<Backend = Vulkan>,
        tree_slot_count: u32,
        frontier_capacity: u32,
        budget: u32,
        prng_seed: u64,
        root_position: u32,
        command_buffer: &mut VkCommandBufferEncoding,
    ) {
        self.0.encode(
            packed_tree,
            frontier,
            nodes,
            token_ids,
            seeds,
            tree_slot_count,
            frontier_capacity,
            budget,
            prng_seed as u32,
            (prng_seed >> 32) as u32,
            root_position,
            command_buffer,
        );
    }
}
