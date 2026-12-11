#[cfg(any(backend = "cpu", backend = "webgpu"))]
use crate::backends::common::kernel::Unsupported;
use crate::backends::common::{Backend, BufferMut, BufferRef, CommandBuffer, kernel::attention::KeyBlocks};

pub trait IndexerKernel<B: Backend>: Sized + Send + Sync {
    fn is_supported(context: &B::Context) -> bool;

    fn new(
        context: &B::Context,
        num_heads: u32,
        head_dim: u32,
        compression_ratio: u32,
    ) -> Result<Self, B::Error>;

    fn prepare_draft_blocks(
        &self,
        trie: Option<impl BufferRef<B>>,
        rows: u32,
        prefix: u32,
        block_token_rows: impl BufferMut<B>,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer<B>>::Encoding,
    );

    fn select_blocks(
        &self,
        query_codes: impl BufferRef<B>,
        query_scales: impl BufferRef<B>,
        key_codes: impl BufferRef<B>,
        key_scales: impl BufferRef<B>,
        rows: u32,
        prefix_len: u32,
        cached_block_row: u32,
        candidates: u32,
        selected: KeyBlocks<impl BufferMut<B>>,
        trie: Option<impl BufferRef<B>>,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer<B>>::Encoding,
    ) -> Result<(), B::Error>;
}

#[cfg(any(backend = "cpu", backend = "webgpu"))]
impl<B: Backend> IndexerKernel<B> for Unsupported<B> {
    fn is_supported(_context: &B::Context) -> bool {
        false
    }

    fn new(
        _context: &B::Context,
        _num_heads: u32,
        _head_dim: u32,
        _compression_ratio: u32,
    ) -> Result<Self, B::Error> {
        unreachable!("unsupported indexer should not be constructed")
    }

    fn prepare_draft_blocks(
        &self,
        _trie: Option<impl BufferRef<B>>,
        _rows: u32,
        _prefix: u32,
        _block_token_rows: impl BufferMut<B>,
        _command_buffer: &mut <B::CommandBuffer as CommandBuffer<B>>::Encoding,
    ) {
        unreachable!("unsupported indexer cannot encode")
    }

    fn select_blocks(
        &self,
        _query_codes: impl BufferRef<B>,
        _query_scales: impl BufferRef<B>,
        _key_codes: impl BufferRef<B>,
        _key_scales: impl BufferRef<B>,
        _rows: u32,
        _prefix_len: u32,
        _cached_block_row: u32,
        _candidates: u32,
        _selected: KeyBlocks<impl BufferMut<B>>,
        _trie: Option<impl BufferRef<B>>,
        _command_buffer: &mut <B::CommandBuffer as CommandBuffer<B>>::Encoding,
    ) -> Result<(), B::Error> {
        unreachable!("unsupported indexer cannot encode")
    }
}
