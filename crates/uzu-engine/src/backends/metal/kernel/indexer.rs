use crate::{
    backends::{
        common::{
            Backend, BufferMut, BufferRef, CommandBufferEncoding, CpuBuffer,
            kernel::{attention::KeyBlocks, indexer::IndexerKernel},
        },
        metal::{
            Metal,
            command_buffer::MetalCommandBufferEncoding,
            context::MetalContext,
            error::MetalError,
            gpu_types::{
                attention::{PREPARE_DRAFT_BLOCKS_THREADS, SELECT_BUCKETS},
                kv_layout,
            },
            kernel::{AttentionBlockScoreMetalKernel, PrepareDraftBlocksMetalKernel, RadixTopKSmallMetalKernel},
        },
    },
    data_type::DataType,
};

pub struct IndexerMetalKernel {
    compression_ratio: u32,
    use_mxu: bool,
    prepare_draft: [[PrepareDraftBlocksMetalKernel; 2]; 2],
    scorers: [[AttentionBlockScoreMetalKernel; 2]; 2],
    top_k: RadixTopKSmallMetalKernel,
}

impl IndexerMetalKernel {
    pub fn new(
        context: &MetalContext,
        num_heads: u32,
        head_dim: u32,
        compression_ratio: u32,
        use_mxu: bool,
    ) -> Result<Self, MetalError> {
        let scorer = |is_trie, has_selection| {
            AttentionBlockScoreMetalKernel::new(
                context,
                num_heads,
                head_dim,
                use_mxu,
                compression_ratio,
                is_trie,
                has_selection,
            )
        };
        let draft = |is_trie, publishes| PrepareDraftBlocksMetalKernel::new(context, is_trie, publishes);
        Ok(Self {
            compression_ratio,
            use_mxu,
            prepare_draft: [[draft(false, false)?, draft(true, false)?], [draft(false, true)?, draft(true, true)?]],
            scorers: [[scorer(false, false)?, scorer(true, false)?], [scorer(false, true)?, scorer(true, true)?]],
            top_k: RadixTopKSmallMetalKernel::new(context, DataType::F16, false, false, false, false)?,
        })
    }
}

impl IndexerKernel for IndexerMetalKernel {
    type Backend = Metal;

    fn is_supported(_context: &MetalContext) -> bool {
        true
    }

    fn new(
        context: &MetalContext,
        num_heads: u32,
        head_dim: u32,
        compression_ratio: u32,
    ) -> Result<Self, MetalError> {
        Self::new(context, num_heads, head_dim, compression_ratio, context.supports_mxu)
    }

    fn prepare_draft_blocks(
        &self,
        trie: Option<impl BufferRef<Backend = Metal>>,
        rows: u32,
        prefix: u32,
        block_token_rows: impl BufferMut<Backend = Metal>,
        command_buffer: &mut MetalCommandBufferEncoding,
    ) {
        // Arrives at the counter of the matmul that precedes the sparse layer.
        let mut published = command_buffer.published_completion.take();
        if let Some((completion, _)) = &mut published {
            MetalCommandBufferEncoding::expect_arrivals(completion, rows.div_ceil(PREPARE_DRAFT_BLOCKS_THREADS));
            command_buffer.forget_writes(&*completion);
        }
        self.prepare_draft[usize::from(published.is_some())][usize::from(trie.is_some())].encode(
            trie,
            block_token_rows,
            rows,
            prefix,
            self.compression_ratio,
            published.as_mut().map(|(completion, _)| completion),
            command_buffer,
        );
        command_buffer.published_completion = published;
    }

    fn select_blocks(
        &self,
        query_codes: impl BufferRef<Backend = Metal>,
        query_scales: impl BufferRef<Backend = Metal>,
        key_codes: impl BufferRef<Backend = Metal>,
        key_scales: impl BufferRef<Backend = Metal>,
        rows: u32,
        prefix_len: u32,
        cached_block_row: u32,
        candidates: u32,
        mut selected: KeyBlocks<impl BufferMut<Backend = Metal>>,
        trie: Option<impl BufferRef<Backend = Metal>>,
        command_buffer: &mut MetalCommandBufferEncoding,
    ) -> Result<(), MetalError> {
        let blocks = selected.blocks_per_query;
        assert!(rows > 0 && blocks > 0 && blocks <= candidates);
        assert!(blocks <= crate::backends::common::kernel::radix_top_k_small::MAX_K);
        let mut scores =
            command_buffer.allocate_scratch(rows as usize * candidates as usize * size_of::<half::f16>())?;
        let id_bytes = rows as usize * blocks as usize * size_of::<u32>();
        let fold = folds_selection(
            command_buffer.context.gpu_core_count,
            score_tiling(self.use_mxu, rows, true).0,
            rows,
            candidates,
        );
        let (rows_per_group, blocks_per_group) = score_tiling(self.use_mxu, rows, fold);
        let row_groups = rows.div_ceil(rows_per_group);
        let mut zeroed_words = |words: usize| -> Result<_, MetalError> {
            let mut buffer = command_buffer.allocate_constant(words * size_of::<u32>())?;
            buffer.as_slice_mut::<u32>().fill(0);
            Ok(buffer)
        };
        let mut arrivals = fold.then(|| zeroed_words(row_groups as usize)).transpose()?;
        let mut row_histograms = fold.then(|| zeroed_words(rows as usize * SELECT_BUCKETS as usize)).transpose()?;
        let max_selectors = max_selectors(command_buffer.context.gpu_core_count, row_groups);
        self.scorers[usize::from(fold)][usize::from(trie.is_some())].encode(
            query_codes,
            query_scales,
            key_codes,
            key_scales,
            &mut scores,
            0,
            rows,
            rows,
            prefix_len,
            cached_block_row,
            rows_per_group,
            blocks_per_group,
            candidates,
            fold.then(|| selected.query_blocks.reborrow().subrange_mut(..id_bytes)),
            arrivals.as_mut(),
            row_histograms.as_mut(),
            fold.then_some(blocks),
            fold.then_some(max_selectors),
            trie,
            command_buffer,
        );
        if fold {
            return Ok(());
        }
        self.top_k.encode(
            &scores,
            selected.query_blocks.subrange_mut(..id_bytes),
            None::<&mut <Metal as Backend>::ScratchBuffer>,
            rows,
            candidates,
            blocks,
            None::<&mut <Metal as Backend>::ScratchBuffer>,
            None::<&<Metal as Backend>::ScratchBuffer>,
            1,
            command_buffer,
        );
        Ok(())
    }
}

const SIMD_FRAGMENT_ROWS: u32 = 8;
const SCORE_MAX_QUERY_FRAGMENTS: u32 = 4;
const SCORE_BLOCKS_PER_GROUP: u32 = 128;
const SELECT_FOLD_SCORES: u32 = 1 << 17;
const SELECT_FOLD_COLUMNS_PER_CORE: u32 = 500;

/// Whether BlockScore also selects, up to SELECT_FOLD_SCORES scores; past that the separate RadixTopK is faster. A
/// selector walks its row's columns serially and the selectors take the rows of a row group in turns, so the last
/// block group waits `rounds * candidates` columns: more than 500 per core (10, 12, 20 cores measured) and RadixTopK,
/// which selects all rows at once, wins.
pub fn folds_selection(
    gpu_cores: u32,
    rows_per_group: u32,
    rows: u32,
    candidates: u32,
) -> bool {
    let group_rows = rows.min(rows_per_group);
    let selectors = max_selectors(gpu_cores, rows.div_ceil(rows_per_group)).min(group_rows);
    rows * candidates <= SELECT_FOLD_SCORES
        && group_rows.div_ceil(selectors) * candidates <= SELECT_FOLD_COLUMNS_PER_CORE * gpu_cores
}

/// Selectors wait for their row group's last block group: at most half the cores wait at once.
pub fn max_selectors(
    gpu_cores: u32,
    row_groups: u32,
) -> u32 {
    (gpu_cores / (2 * row_groups)).max(1)
}

pub fn score_tiling(
    use_mxu: bool,
    rows: u32,
    fold: bool,
) -> (u32, u32) {
    let fragment_rows = if use_mxu {
        kv_layout::TILE_DIMS
    } else {
        SIMD_FRAGMENT_ROWS
    };
    // The fold keeps one fragment per row group, so more threadgroups select.
    if fold {
        return (fragment_rows, SCORE_BLOCKS_PER_GROUP);
    }
    let rows_per_group = rows.next_power_of_two().clamp(fragment_rows, SCORE_MAX_QUERY_FRAGMENTS * fragment_rows);
    (rows_per_group, SCORE_BLOCKS_PER_GROUP)
}
