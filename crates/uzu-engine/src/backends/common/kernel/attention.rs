use std::error::Error;

use crate::{
    backends::common::{Backend, BufferRef, CommandBuffer, Kernels, kernel::kv_layout::KVLayout},
    data_type::DataType,
    encodable_block::mixer::attention::KVCacheState,
};

pub trait AttentionKernel: Sized + Send + Sync {
    type Backend: Backend<Kernels: Kernels<AttentionKernel = Self>>;
    type Error: Error + Send + 'static;

    fn new(
        context: &<Self::Backend as Backend>::Context,
        config: AttentionKernelConfig,
    ) -> Result<Self, Self::Error>;

    fn kv_layout(&self) -> KVLayout;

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
            impl BufferRef<Backend = Self::Backend>,
        >,
        command_buffer: &mut <<Self::Backend as Backend>::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<<Self::Backend as Backend>::ScratchBuffer, Self::Error>;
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
    pub token_logit_bias: Option<TokenLogitBiasConfig>,
}

#[derive(Clone, Copy)]
pub struct TokenLogitBiasConfig {
    /// Distance in elements between consecutive tokens' rows of `TokenLogitBias::sinks`.
    pub sink_row_stride: u32,
    pub relative_channels: u32,
    pub relative_extent: u32,
}

pub struct AttentionArguments<
    'a,
    B: Backend,
    TT: BufferRef<Backend = B>,
    GT: BufferRef<Backend = B>,
    ST: BufferRef<Backend = B>,
    BT: BufferRef<Backend = B>,
> {
    pub suffix_length: u32,
    pub trie: Option<TT>,
    pub key_blocks: Option<KeyBlocks<ST>>,
    pub sinks: Option<&'a B::GlobalGpuBuffer>,
    pub cache: KVCacheState,
    pub gate: Option<GT>,
    pub token_logit_bias: Option<TokenLogitBias<'a, B, BT>>,
}

pub struct TokenLogitBias<'a, B: Backend, BT: BufferRef<Backend = B>> {
    pub sinks: BT,
    pub relative_states: BT,
    pub relative_profiles: &'a B::GlobalGpuBuffer,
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
