use std::range::Range;

use metal::MTLBuffer;
use objc2::{rc::Retained, runtime::ProtocolObject};

use crate::backends::{
    common::{Backend, GpuBuffer, RetainedBufferPool, allocator::block::BlockAllocation},
    metal::{Metal, buffer::dense::MetalDenseBuffer},
};

pub mod dense;
pub mod sparse;

pub(super) trait MetalBufferExt: GpuBuffer<Metal> {
    fn downcast(
        &self,
        retain: Option<&mut RetainedBufferPool<BlockAllocation<MetalDenseBuffer>>>,
    ) -> (&Retained<ProtocolObject<dyn MTLBuffer>>, usize) {
        let buffer = self.as_any();
        if let Some(buffer) = buffer.downcast_ref::<<Metal as Backend>::GlobalGpuBuffer>() {
            if let Some(pool) = retain {
                pool.retain(buffer);
            }
            let allocation = buffer.inner();
            (allocation.backing_buffer().mtl_buffer(), allocation.range().start)
        } else if let Some(buffer) = buffer.downcast_ref::<<Metal as Backend>::ConstantBuffer>() {
            let page = buffer.page();
            (page.backing_buffer().mtl_buffer(), page.range().start + buffer.range().start)
        } else if let Some(buffer) = buffer.downcast_ref::<<Metal as Backend>::ScratchBuffer>() {
            let page = buffer.page();
            (page.backing_buffer().mtl_buffer(), page.range().start + buffer.range().start)
        } else if let Some(buffer) = buffer.downcast_ref::<<Metal as Backend>::SparseBuffer>() {
            (buffer.mtl_buffer(), 0)
        } else {
            unreachable!()
        }
    }

    fn gpu_address_and_retain(
        &self,
        pool: &mut RetainedBufferPool<BlockAllocation<MetalDenseBuffer>>,
    ) -> u64 {
        let (mtl_buffer, offset) = self.downcast(Some(pool));
        mtl_buffer.gpu_address() + offset as u64
    }

    fn gpu_address(&self) -> u64 {
        let (buffer, offset) = self.downcast(None);
        buffer.gpu_address() + offset as u64
    }

    fn gpu_address_subrange(
        &self,
        subrange: Range<usize>,
    ) -> Range<u64> {
        assert!(subrange.end <= self.size(), "subrange overflow: subrange={:?} length={}", subrange, self.size());
        let buffer_pointer = self.gpu_address();
        ((buffer_pointer + subrange.start as u64)..(buffer_pointer + subrange.end as u64)).into()
    }
}

impl<T: GpuBuffer<Metal> + ?Sized> MetalBufferExt for T {}
