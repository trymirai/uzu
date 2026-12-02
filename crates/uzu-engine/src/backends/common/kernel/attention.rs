use std::error::Error;

use crate::{
    backends::common::{
        Backend, BufferMut, BufferRef, CommandBufferEncoding,
        kernel::kv_layout::{KVLayout, KVPlane},
    },
    data_type::DataType,
    encodable_block::mixer::attention::KVCacheState,
};

pub trait AttentionKernel<B: Backend>: Sized + Send + Sync {
    type Error: Error + Send + 'static;

    fn new(
        context: &B::Context,
        config: AttentionKernelConfig,
    ) -> Result<Self, Self::Error>;

    fn kv_layout(&self) -> KVLayout;

    /// Copies between logical token-major rows and this backend's physical KV layout.
    fn copy_kv_rows(
        src: impl BufferRef<B>,
        dst: impl BufferMut<B>,
        layout: KVLayout,
        plane: KVPlane,
        first: u32,
        count: u32,
        restore: bool,
        command: &mut B::Encoder,
    ) -> Result<(), B::Error> {
        let stride = plane.row_bytes(layout);
        let offset = first as usize * stride;
        let range = offset..offset + count as usize * stride;
        if restore {
            command.encode_copy(src, dst.subrange_mut(range));
        } else {
            command.encode_copy(src.subrange(range), dst);
        }
        Ok(())
    }

    fn encode(
        &self,
        input: AttentionInput<impl BufferRef<B>, impl BufferRef<B>, impl BufferRef<B>>,
        arguments: AttentionArguments<impl BufferRef<B>, impl BufferRef<B>, impl BufferRef<B>, impl BufferRef<B>>,
        command_buffer: &mut B::Encoder,
    ) -> Result<B::ScratchBuffer, Self::Error>;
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
    pub sink_row_stride: u32,
    pub relative_extent: u32,
}

pub struct AttentionArguments<TT, GT, ST, BT> {
    pub suffix_length: u32,
    pub trie: Option<TT>,
    pub key_blocks: Option<KeyBlocks<ST>>,
    pub sinks: Option<BT>,
    pub cache: KVCacheState,
    pub gate: Option<GT>,
    pub relative_logits: Option<BT>,
}

pub struct KeyBlocks<ST> {
    pub query_blocks: ST,
    pub blocks_per_query: u32,
}

#[derive(Clone, Copy)]
pub struct AttentionInput<QT, KT, VT> {
    pub query_codes: QT,
    pub query_scales: QT,
    pub k_codes: KT,
    pub k_scales: KT,
    pub v_codes: VT,
    pub v_scales: VT,
}
