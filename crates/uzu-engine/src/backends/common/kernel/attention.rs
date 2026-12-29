use std::{error::Error, range::Range};

use crate::{
    backends::common::{
        Backend, BufferRef, Context, CpuBuffer, GlobalBufferCpuGpu, GpuBuffer, kernel::kv_layout::KVLayout,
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

    fn encode(
        &self,
        input: AttentionInput<impl BufferRef<B>, impl BufferRef<B>, impl BufferRef<B>>,
        arguments: AttentionArguments<impl BufferRef<B>, impl BufferRef<B>, impl BufferRef<B>, impl BufferRef<B>>,
        command_buffer: &mut B::Encoder,
    ) -> Result<B::ScratchBuffer, Self::Error>;

    /// Keys in a tile, the granularity of demotion, or `None` when this kernel can't read INT4 rows.
    fn demotion_tile_keys(&self) -> Option<u32> {
        None
    }

    /// [`Self::encode`] for a cache with demoted rows. Their INT8 codes are never read.
    fn encode_mixed(
        &self,
        _input: AttentionInput<impl BufferRef<B>, &dyn GpuBuffer<B>, &dyn GpuBuffer<B>>,
        _demoted: DemotedCodes<'_, B>,
        _arguments: AttentionArguments<impl BufferRef<B>, impl BufferRef<B>, impl BufferRef<B>, impl BufferRef<B>>,
        _command_buffer: &mut B::Encoder,
    ) -> Result<B::ScratchBuffer, Self::Error> {
        unreachable!("the kernel does not support demotion")
    }

    /// Writes the INT4 codes of whole tiles of keys.
    fn encode_demote(
        &self,
        _int8: [&dyn GpuBuffer<B>; 2],
        _int4: [&mut dyn GpuBuffer<B>; 2],
        _tiles: Range<u32>,
        _command_buffer: &mut B::Encoder,
    ) -> Result<(), B::Error> {
        unreachable!("the kernel does not support demotion")
    }
}

/// Packed INT4 keys and values. They share the scales of the INT8 ones.
pub struct DemotedCodes<'a, B: Backend> {
    pub k_codes: &'a dyn GpuBuffer<B>,
    pub v_codes: &'a dyn GpuBuffer<B>,
    pub placement: &'a KVPlacement<B>,
}

/// Which tiles of keys are INT4. Immutable, so queued work can keep reading its lists.
pub struct KVPlacement<B: Backend> {
    /// Sorted, disjoint and not adjacent, in tiles.
    demoted: Box<[Range<u32>]>,
    tile_keys: u32,
    pub int4_tiles: B::GlobalGpuBuffer,
    pub int4_count: u32,
    /// INT8 tiles before the last INT4 one. All later tiles are INT8.
    pub int8_tiles: B::GlobalGpuBuffer,
    pub int8_count: u32,
    /// A bit per tile up to the last INT4 one, set for INT4.
    pub int4_bits: B::GlobalGpuBuffer,
    pub int4_bit_count: u32,
}

impl<B: Backend> KVPlacement<B> {
    pub fn new(
        demoted: Box<[Range<u32>]>,
        tile_keys: u32,
        context: &B::Context,
    ) -> Result<Self, B::Error> {
        assert!(
            !demoted.is_empty()
                && demoted.iter().all(|range| range.start < range.end)
                && demoted.windows(2).all(|pair| pair[0].end < pair[1].start),
            "demoted ranges must be sorted, disjoint and coalesced"
        );
        let upload = |tiles: Vec<u32>| -> Result<_, B::Error> {
            let count = tiles.len() as u32;
            // No empty buffers.
            let mut buffer = context.create_buffer_cpu_gpu(tiles.len().max(1) * size_of::<u32>())?;
            buffer.as_slice_mut::<u32>()[..tiles.len()].copy_from_slice(&tiles);
            Ok((buffer.handoff()?, count))
        };
        let (int4_tiles, int4_count) = upload(demoted.iter().flat_map(|range| range.iter()).collect())?;
        let gap_starts = std::iter::once(0).chain(demoted.iter().map(|range| range.end));
        let gaps = gap_starts.zip(demoted.iter().map(|range| range.start));
        let (int8_tiles, int8_count) = upload(gaps.flat_map(|(start, end)| start..end).collect())?;
        let int4_bit_count = demoted.last().unwrap().end;
        let mut bits = vec![0u32; int4_bit_count.div_ceil(u32::BITS) as usize];
        for tile in demoted.iter().flat_map(|range| range.iter()) {
            bits[(tile / u32::BITS) as usize] |= 1 << (tile % u32::BITS);
        }
        let (int4_bits, _) = upload(bits)?;
        Ok(Self {
            demoted,
            tile_keys,
            int4_tiles,
            int4_count,
            int8_tiles,
            int8_count,
            int4_bits,
            int4_bit_count,
        })
    }

    pub fn tile_keys(&self) -> u32 {
        self.tile_keys
    }

    pub fn demoted_tiles(&self) -> &[Range<u32>] {
        &self.demoted
    }

    /// Keys up to the end of the last demoted tile. Rows are never written below it.
    pub fn frozen_keys(&self) -> u32 {
        self.demoted.last().map_or(0, |range| range.end) * self.tile_keys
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
