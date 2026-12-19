use crate::{
    backends::{
        common::{
            Backend, BufferMut, BufferRef, CommandBufferEncoding,
            kernel::{
                attention::KeyBlocks,
                indexer::IndexerKernel,
                radix_top_k_small::{MAX_K, RadixTopKSmall},
            },
        },
        vulkan::{
            Error, VkCommandBufferEncoding, VkContext, Vulkan,
            kernel::{AttentionBlockScoreVulkanKernel, PrepareDraftBlocksVulkanKernel, VkRadixTopKSmall},
        },
    },
    data_type::DataType,
};

pub struct VkIndexerKernel {
    compression_ratio: u32,
    prepare_draft: [PrepareDraftBlocksVulkanKernel; 2],
    scorers: [AttentionBlockScoreVulkanKernel; 2],
    top_k: VkRadixTopKSmall,
}

impl IndexerKernel<Vulkan> for VkIndexerKernel {
    fn is_supported(_context: &VkContext) -> bool {
        true
    }

    fn new(
        context: &VkContext,
        num_heads: u32,
        head_dim: u32,
        compression_ratio: u32,
    ) -> Result<Self, Error> {
        let scorer =
            |is_trie| AttentionBlockScoreVulkanKernel::new(context, head_dim, num_heads, compression_ratio, is_trie);
        Ok(Self {
            compression_ratio,
            prepare_draft: [
                PrepareDraftBlocksVulkanKernel::new(context, false)?,
                PrepareDraftBlocksVulkanKernel::new(context, true)?,
            ],
            scorers: [scorer(false)?, scorer(true)?],
            top_k: VkRadixTopKSmall::new(context)?,
        })
    }

    fn prepare_draft_blocks(
        &self,
        trie: Option<impl BufferRef<Vulkan>>,
        rows: u32,
        prefix: u32,
        block_token_rows: impl BufferMut<Vulkan>,
        command_buffer: &mut VkCommandBufferEncoding,
    ) {
        self.prepare_draft[usize::from(trie.is_some())].encode(
            trie,
            block_token_rows,
            rows,
            prefix,
            self.compression_ratio,
            command_buffer,
        );
    }

    fn select_blocks(
        &self,
        query_codes: impl BufferRef<Vulkan>,
        query_scales: impl BufferRef<Vulkan>,
        key_codes: impl BufferRef<Vulkan>,
        key_scales: impl BufferRef<Vulkan>,
        query_suffix: std::ops::Range<u32>,
        prefix_len: u32,
        cached_block_row: u32,
        candidates: u32,
        selected: KeyBlocks<impl BufferMut<Vulkan>>,
        trie: Option<impl BufferRef<Vulkan>>,
        command_buffer: &mut VkCommandBufferEncoding,
    ) -> Result<(), Error> {
        let rows = query_suffix.end - query_suffix.start;
        let blocks = selected.blocks_per_query;
        assert!(rows > 0 && blocks > 0 && blocks <= candidates && blocks <= MAX_K);
        let mut scores = command_buffer.allocate_scratch_for_shape(&[rows, candidates], DataType::BF16)?;
        self.scorers[usize::from(trie.is_some())].encode(
            query_codes,
            query_scales,
            key_codes,
            key_scales,
            &mut scores,
            query_suffix.start,
            rows,
            query_suffix.end,
            prefix_len,
            cached_block_row,
            candidates,
            trie,
            command_buffer,
        );
        let id_bytes = rows as usize * blocks as usize * size_of::<u32>();
        self.top_k.encode_optional(
            &scores,
            selected.query_blocks.subrange_mut(..id_bytes),
            None::<&mut <Vulkan as Backend>::ScratchBuffer>,
            rows,
            candidates,
            blocks,
            false,
            command_buffer,
        )
    }
}
