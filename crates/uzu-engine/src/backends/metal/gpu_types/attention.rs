//! Attention kernel parameter structs.

/// Parameters for the GEMM attention kernel.
///
/// All strides are in **elements**, not bytes.
/// Q/K/V/O are treated as 3D tensors with strides for:
/// - `[0]` batch
/// - `[1]` head (or kv-head for K/V)
/// - `[2]` sequence (row stride for [seq, head_dim])
#[repr(C)]
#[derive(Debug, Default, Copy, Clone)]
pub struct AttnParams {
    pub q_strides: [u32; 3],
    pub k_strides: [u32; 3],
    pub v_strides: [u32; 3],
    pub o_strides: [u32; 3],
    pub gqa_factor: u32,
    pub scale: f32,
    /// Query length (suffix length)
    pub q_len: u32,
    /// Key length (prefix + suffix)
    pub k_len: u32,
    /// Absolute offset of the first query token in the full key sequence.
    /// For LLM decode/prefill this is the segment prefix length.
    pub q_off: u32,
    /// Key tiling: ceil(k_len / BK)
    pub nk: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub enum SparseLayerStage {
    IndexPrepare = 0,
    Score = 1,
    Prepare = 2,
    Matrix = 3,
    Combine = 4,
    SelectCount = 5,
    SelectWrite = 6,
}

/// Words between two counters of AttentionSparseLayer: each sits on a cache line of its own.
pub const COUNTER_STRIDE: u32 = 16;
/// Splits beyond this lose (b4: 30 splits +1.3 us, 32 +2 us), and the combine holds one partial pair per split in registers.
pub const SPARSE_LAYER_MAX_SPLITS: u32 = 24;
pub const SELECT_BUCKETS: u32 = 256;
pub const SELECT_CHUNK_COLUMNS: u32 = 2048;
/// Words one chunk of the chunk-parallel selection publishes: counts by low byte, then the keys above the bucket.
pub const SELECT_CHUNK_WORDS: u32 = SELECT_BUCKETS + 1;
pub const PREPARE_DRAFT_BLOCKS_THREADS: u32 = 128;

#[repr(C)]
#[derive(Debug, Default, Copy, Clone)]
pub struct SparseLayerParams {
    pub prefix_tokens: u32,
    /// Index cache row of the first committed block.
    pub cached_block_row: u32,
    pub rows_per_group: u32,
    pub blocks_per_group: u32,
    pub candidate_blocks: u32,
    pub blocks_per_query: u32,
    pub max_selectors: u32,
    /// Chunks per row of the chunk-parallel selection; 0 selects in the last block groups to score.
    pub select_chunks: u32,
    pub num_splits: u32,
    /// Partial rows per split and KV head.
    pub padded_rows: u32,
    pub gate_row_stride: u32,
    /// Elements from the start of a QKVG row to its gate.
    pub gate_input_offset: u32,
    pub prepare_tasks: u32,
    pub input_row_stride: u32,
    pub rope_dim: u32,
    pub rope_scale: f32,
    pub rope_position_offset: u32,
    pub index_prepare_tasks: u32,
    /// Elements from the start of a QKVG row to its indexer heads.
    pub index_input_offset: u32,
    /// Byte offsets into the workspace, this one and the next six.
    pub scores_offset: u32,
    pub index_query_codes_offset: u32,
    pub index_query_scales_offset: u32,
    pub partial_values_offset: u32,
    pub partial_maxima_offset: u32,
    pub partial_denominators_offset: u32,
    pub select_chunks_offset: u32,
}
