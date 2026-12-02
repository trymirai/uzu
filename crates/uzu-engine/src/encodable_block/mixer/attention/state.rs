use std::any::Any;

use crate::{
    backends::common::{
        Backend, CommandBufferEncoding, Context, DeviceCapabilities, GpuBuffer, Kernels, SparseBuffer,
        gpu_types::{kv_cache_update::Copy, ring::RingParams},
        kernel::{
            AttentionKernel, KVCacheUpdateKernel,
            kv_layout::{KVLayout, KVPlane},
        },
    },
    encodable_block::{
        batch_topology::BatchTopology,
        convolution::CausalConvState,
        mixer::{
            MixerState,
            attention::{Attention, indexer::IndexerCache},
        },
    },
    model_state::{StateAllocationError, StateError, StateTransfer},
};

pub const ATTENTION_SUFFIX_CAPACITY: u32 = 4096; // TODO: remove hardcoded suffix capacity

#[derive(Clone, Copy)]
pub struct KVCacheState {
    context_length: u32,
    ring_capacity: Option<u32>,
    rope_position: u32,
}

impl KVCacheState {
    pub fn new(
        context_length: u32,
        ring_capacity: Option<u32>,
    ) -> Self {
        assert!(ring_capacity != Some(0), "zero ring capacity");
        Self {
            context_length,
            ring_capacity,
            rope_position: context_length,
        }
    }

    pub fn context_length(self) -> u32 {
        self.context_length
    }

    pub fn rope_position(self) -> u32 {
        self.rope_position
    }

    pub fn prefix_len(self) -> u32 {
        self.required_prefix_len(self.context_length)
    }

    pub fn ring_params(self) -> Option<RingParams> {
        let ring_length = self.prefix_len();
        // Rows are written round-robin, so once the ring is full the oldest one is the next to be overwritten.
        self.ring_capacity.map(|capacity| RingParams {
            ring_offset: (self.context_length - ring_length) % capacity,
            ring_length,
        })
    }

    fn required_prefix_len(
        self,
        context_length: u32,
    ) -> u32 {
        self.ring_capacity.map_or(context_length, |capacity| context_length.min(capacity))
    }

    fn accept(
        &mut self,
        accepted_indices: &[u32],
        rope_advance: u32,
    ) -> Vec<Copy> {
        assert!(accepted_indices.is_sorted_by(|a, b| a < b), "unsorted accept");
        let suffix_base = self.prefix_len();
        let count = accepted_indices.len() as u32;

        let mut copies = Vec::with_capacity(accepted_indices.len());
        for (index, accepted_index) in accepted_indices.iter().copied().enumerate() {
            let source = suffix_base + accepted_index;
            let destination = self.ring_capacity.map_or(self.context_length, |capacity| self.context_length % capacity);
            // A copy is dead when a later accept in the same batch overwrites its
            // destination; emitting it would alias in a single kernel dispatch.
            let is_dead = self.ring_capacity.is_some_and(|capacity| index as u32 + capacity < count);
            if !is_dead && source != destination {
                copies.push(Copy {
                    source,
                    destination,
                });
            }
            self.context_length += 1;
        }

        self.rope_position += rope_advance;
        copies
    }
}

pub struct KVCache<B: Backend> {
    pub layout: KVLayout,
    pub k_codes: Box<dyn GpuBuffer<B>>,
    pub v_codes: Box<dyn GpuBuffer<B>>,
    pub k_scales: Box<dyn GpuBuffer<B>>,
    pub v_scales: Box<dyn GpuBuffer<B>>,
}

impl<B: Backend> KVCache<B> {
    fn allocate(
        layout: KVLayout,
        prefix: u32,
        suffix: u32,
        mut allocate_buffer: impl FnMut(usize) -> Result<Box<dyn GpuBuffer<B>>, B::Error>,
    ) -> Result<Self, StateAllocationError<B>> {
        let (code_bytes, scale_bytes) = layout
            .buffer_sizes(prefix, suffix)
            .ok_or(StateAllocationError::InvalidCapacity("attention KV cache size overflow"))?;
        let mut allocate = |bytes| allocate_buffer(bytes).map_err(StateAllocationError::Backend);
        Ok(Self {
            k_codes: allocate(code_bytes)?,
            v_codes: allocate(code_bytes)?,
            k_scales: allocate(scale_bytes)?,
            v_scales: allocate(scale_bytes)?,
            layout,
        })
    }

    pub fn allocate_scratch(
        layout: KVLayout,
        max_elements: u32,
        command_buffer: &mut B::Encoder,
    ) -> Result<Self, StateAllocationError<B>> {
        Self::allocate(layout, 0, max_elements, |bytes| Ok(Box::new(command_buffer.allocate_scratch(bytes)?)))
    }
}

pub(super) fn allocate_sparse_or_dense<B: Backend>(
    context: &B::Context,
    bytes: usize,
) -> Result<Box<dyn GpuBuffer<B>>, B::Error> {
    Ok(if context.device_capabilities().contains(DeviceCapabilities::SPARSE_BUFFERS) {
        Box::new(context.create_sparse_buffer(bytes)?)
    } else {
        Box::new(context.create_buffer_gpu(bytes)?)
    })
}

pub(super) fn map_sparse<B: Backend>(
    buffer: &mut dyn GpuBuffer<B>,
    bytes: usize,
) -> Result<(), StateAllocationError<B>> {
    if bytes > buffer.size() {
        return Err(StateAllocationError::InvalidCapacity("attention KV cache capacity exceeded"));
    }
    match (buffer as &mut dyn Any).downcast_mut::<B::SparseBuffer>() {
        Some(sparse) => sparse.map(bytes).map_err(StateAllocationError::Backend),
        None => Ok(()),
    }
}

pub struct AttentionState<B: Backend> {
    pub indexer: Option<IndexerCache<B>>,
    cache: KVCacheState,
    pub kv: KVCache<B>,
    pub conv: Option<[CausalConvState<B>; 2]>,
    kv_cache_update: <B::Kernels as Kernels<B>>::KVCacheUpdateKernel,
}

impl<B: Backend> AttentionState<B> {
    pub fn cache(&self) -> KVCacheState {
        self.cache
    }

    /// Advances past `length` positions that are never read, leaving their keys and values unwritten.
    pub fn skip(
        &mut self,
        length: u32,
    ) {
        self.cache.context_length += length;
        self.cache.rope_position += length;
    }

    pub fn create_empty(
        attention: &Attention<B>,
        max_context_length: Option<u32>,
        context: &B::Context,
    ) -> Result<Self, StateAllocationError<B>> {
        let max_prefix_elements = attention
            .ring_capacity
            .or(max_context_length)
            .ok_or(StateAllocationError::InvalidCapacity("full attention requires a finite context capacity"))?;
        let layout = attention.kernel.kv_layout();
        let kv = KVCache::allocate(layout, max_prefix_elements, ATTENTION_SUFFIX_CAPACITY, |bytes| {
            allocate_sparse_or_dense(context, bytes)
        })?;
        let kv_cache_update = <B::Kernels as Kernels<B>>::KVCacheUpdateKernel::new(
            context,
            layout.head_dim,
            layout.num_kv_heads,
            layout.backend_opaque_layout,
            false,
        )
        .map_err(StateAllocationError::Backend)?;

        let conv = attention
            .stacked
            .as_ref()
            .map(|stacked| -> Result<_, B::Error> {
                let [key_conv, value_conv] = &stacked.convs;
                Ok([key_conv.create_state(context)?, value_conv.create_state(context)?])
            })
            .transpose()
            .map_err(StateAllocationError::Backend)?;

        Ok(Self {
            indexer: if let Some(indexer) = &attention.indexer {
                Some(IndexerCache::new(
                    &indexer.config,
                    attention.rope.as_ref().expect("sparse attention requires RoPE").kind(),
                    max_prefix_elements,
                    context,
                )?)
            } else {
                None
            },
            cache: KVCacheState::new(0, attention.ring_capacity),
            kv,
            conv,
            kv_cache_update,
        })
    }
}

impl<B: Backend> MixerState<B> for AttentionState<B> {
    fn transfer(
        &mut self,
        transfer: &mut StateTransfer<B>,
    ) -> Result<(), StateError<B>> {
        if transfer.restoring() {
            self.cache.context_length = transfer.end;
            self.prepare(transfer.end, 0)?;
        } else if self.cache.context_length != transfer.end {
            return Err(StateError::Incomplete);
        }
        transfer.metadata(&mut self.cache.rope_position)?;
        if self.cache.rope_position > self.cache.context_length {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "invalid attention RoPE position").into());
        }
        let kv = &mut self.kv;
        for (buffer, plane) in [
            (&mut kv.k_codes, KVPlane::KeyCodes),
            (&mut kv.v_codes, KVPlane::ValueCodes),
            (&mut kv.k_scales, KVPlane::Scales),
            (&mut kv.v_scales, KVPlane::Scales),
        ] {
            transfer.kv(buffer.as_mut(), kv.layout, plane, self.cache.ring_capacity, 1, 0)?;
        }
        if let Some(indexer) = &mut self.indexer {
            indexer.transfer(transfer)?;
        }
        for tail in self.conv.iter_mut().flatten() {
            tail.transfer(transfer)?;
        }
        Ok(())
    }

    fn prepare(
        &mut self,
        context_length: u32,
        suffix_length: u32,
    ) -> Result<(), StateAllocationError<B>> {
        if suffix_length > ATTENTION_SUFFIX_CAPACITY {
            return Err(StateAllocationError::InvalidCapacity("attention suffix exceeds capacity"));
        }

        let prefix_length = self.cache.required_prefix_len(context_length);
        let (code_bytes, scale_bytes) = self
            .kv
            .layout
            .buffer_sizes(prefix_length, suffix_length)
            .ok_or(StateAllocationError::InvalidCapacity("attention KV cache size overflow"))?;
        map_sparse(self.kv.k_codes.as_mut(), code_bytes)?;
        map_sparse(self.kv.v_codes.as_mut(), code_bytes)?;
        map_sparse(self.kv.k_scales.as_mut(), scale_bytes)?;
        map_sparse(self.kv.v_scales.as_mut(), scale_bytes)?;
        if let Some(indexer) = &mut self.indexer {
            indexer.prepare(prefix_length, suffix_length)?;
        }
        Ok(())
    }

    fn encode_accept(
        &mut self,
        batch_dim: &BatchTopology<B>,
        accepted_indices: &[u32],
        command_buffer: &mut B::Encoder,
    ) -> Result<(), B::Error> {
        if let Some(indexer) = &mut self.indexer {
            indexer.encode_accept(self.cache.prefix_len(), accepted_indices, command_buffer);
        }
        let rope_advance = batch_dim.position_advance(accepted_indices.len() as u32);
        let copies = self.cache.accept(accepted_indices, rope_advance);
        assert!(
            copies
                .iter()
                .try_fold(0, |written, copy| (copy.source >= written).then(|| written.max(copy.destination + 1)))
                .is_some(),
            "copy reads a row an earlier copy wrote"
        );

        if !copies.is_empty() {
            // New rows are written after the ring, no overlap in copy.
            let copies_per_group = if self.cache.ring_capacity.is_some_and(|capacity| copies[0].source >= capacity) {
                4 // tuned on M5 Max
            } else {
                copies.len() as u32
            };
            self.kv_cache_update.encode(
                self.kv.k_codes.as_mut(),
                Some(self.kv.v_codes.as_mut()),
                self.kv.k_scales.as_mut(),
                Some(self.kv.v_scales.as_mut()),
                &copies,
                copies.len() as u32,
                copies_per_group,
                command_buffer,
            );
        }

        for tail in self.conv.iter_mut().flatten() {
            tail.encode_accept(batch_dim, accepted_indices, command_buffer);
        }

        Ok(())
    }
}

#[cfg(test)]
#[path = "../../../../unit/encodable_block/kv_cache_state_test.rs"]
mod tests;
