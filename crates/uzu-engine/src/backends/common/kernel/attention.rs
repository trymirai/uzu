use std::error::Error;

use crate::{
    backends::common::{
        Backend, BufferRef, CommandBuffer, GpuBuffer, Kernels,
        gpu_types::{qkv_norm::QKVNormParams, rope::RoPEKind},
        kernel::kv_layout::KVLayout,
    },
    data_type::DataType,
    encodable_block::mixer::attention::{KVCacheState, rope::RoPEArguments},
};

pub trait AttentionKernel: Sized + Send + Sync {
    type Backend: Backend<Kernels: Kernels<AttentionKernel = Self>>;
    type Error: Error + Send + 'static;

    fn new(
        context: &<Self::Backend as Backend>::Context,
        config: AttentionKernelConfig,
    ) -> Result<Self, Self::Error>;

    fn kv_layout(&self) -> KVLayout;

    fn covers_sparse_layer(
        &self,
        _index_heads: u32,
        _index_head_dim: u32,
        _suffix_length: u32,
        _candidates: u32,
    ) -> bool {
        false
    }

    fn encode(
        &self,
        input: AttentionInput<
            impl BufferRef<Backend = Self::Backend>,
            impl BufferRef<Backend = Self::Backend>,
            impl BufferRef<Backend = Self::Backend>,
        >,
        arguments: AttentionArguments<
            '_,
            Self::Backend,
            impl BufferRef<Backend = Self::Backend>,
            impl BufferRef<Backend = Self::Backend>,
            impl BufferRef<Backend = Self::Backend>,
        >,
        command_buffer: &mut <<Self::Backend as Backend>::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<<Self::Backend as Backend>::ScratchBuffer, Self::Error>;

    /// The whole sparse layer from the QKVG projection: attention prepare, block ranking and selection, attention.
    /// Only called when `covers_sparse_layer` holds.
    fn encode_sparse_layer(
        &self,
        _arguments: SparseLayerArguments<'_, Self::Backend>,
        _command_buffer: &mut <<Self::Backend as Backend>::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<<Self::Backend as Backend>::ScratchBuffer, Self::Error> {
        unreachable!("covers_sparse_layer is false")
    }
}

#[derive(Clone, Copy)]
pub struct AttentionKernelConfig {
    pub head_dim: u32,
    pub num_groups: u32,
    pub num_q_heads: u32,
    pub has_sinks: bool,
    pub gate_row_stride: Option<u32>,
    pub is_kv_cache_ring: bool,
    pub is_causal: bool,
    pub sliding_window_size: Option<u32>,
    pub scale: Option<f32>,
    pub data_type: DataType,
    pub sparse_compression_ratio: Option<u32>,
}

pub struct AttentionArguments<
    'a,
    B: Backend,
    TT: BufferRef<Backend = B>,
    GT: BufferRef<Backend = B>,
    ST: BufferRef<Backend = B>,
> {
    pub suffix_length: u32,
    pub trie: Option<TT>,
    pub key_blocks: Option<KeyBlocks<ST>>,
    pub sinks: Option<&'a B::GlobalGpuBuffer>,
    pub cache: KVCacheState,
    pub gate: Option<GT>,
}

/// The attention prepare inputs and outputs (queries, suffix keys and values) with the indexer work left to the kernel.
pub struct SparseLayerArguments<'a, B: Backend> {
    pub suffix_length: u32,
    pub trie: Option<&'a B::GlobalGpuBuffer>,
    pub cache: KVCacheState,
    pub sinks: Option<&'a B::GlobalGpuBuffer>,
    pub ranking: BlockRanking<'a, B>,
    pub qkvg: &'a B::ScratchBuffer,
    pub row_stride: u32,
    pub norm_params: QKVNormParams,
    pub norm_scales: [Option<&'a B::GlobalGpuBuffer>; 3],
    pub rope_kind: RoPEKind,
    pub rope: Option<RoPEArguments<'a, B>>,
    pub query_codes: &'a mut B::ScratchBuffer,
    pub query_scales: &'a mut B::ScratchBuffer,
    pub k_codes: &'a mut dyn GpuBuffer<Backend = B>,
    pub k_scales: &'a mut dyn GpuBuffer<Backend = B>,
    pub v_codes: &'a mut dyn GpuBuffer<Backend = B>,
    pub v_scales: &'a mut dyn GpuBuffer<Backend = B>,
}

/// The indexer work left to the attention kernel: indexer prepare (queries, pooled draft keys), block scores and the
/// exact selection into `selected`.
pub struct BlockRanking<'a, B: Backend> {
    pub norm_params: QKVNormParams,
    pub norm_scales: [Option<&'a B::GlobalGpuBuffer>; 2],
    pub key_codes: &'a mut B::GlobalGpuBuffer,
    pub key_scales: &'a mut B::GlobalGpuBuffer,
    pub raw_keys: &'a mut B::GlobalGpuBuffer,
    pub raw_rope_coordinates: Option<&'a mut B::GlobalGpuBuffer>,
    pub cached_block_row: u32,
    pub candidates: u32,
    pub selected: KeyBlocks<&'a mut B::ScratchBuffer>,
}

pub struct KeyBlocks<ST> {
    pub query_blocks: ST,
    pub blocks_per_query: u32,
}

#[derive(Clone, Copy)]
pub struct AttentionInput<QT: BufferRef, KT: BufferRef, VT: BufferRef> {
    pub query_codes: QT,
    pub query_scales: QT,
    pub k_codes: KT,
    pub k_scales: KT,
    pub v_codes: VT,
    pub v_scales: VT,
}
