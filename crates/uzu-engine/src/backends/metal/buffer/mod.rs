use std::range::Range;

use metal::MTLBuffer;
use objc2::{rc::Retained, runtime::ProtocolObject};

use crate::backends::{
    common::{Backend, GpuBuffer},
    metal::Metal,
};

pub mod dense;
pub mod sparse;

pub(super) trait MetalBufferExt: GpuBuffer<Metal> {
    fn downcast(&self) -> (&Retained<ProtocolObject<dyn MTLBuffer>>, usize) {
        let buffer = self.as_any();
        if let Some(buffer) = buffer.downcast_ref::<<Metal as Backend>::GlobalGpuBuffer>() {
            (buffer.backing_buffer().mtl_buffer(), buffer.range().start)
        } else if let Some(buffer) = buffer.downcast_ref::<<Metal as Backend>::ConstantBuffer>() {
            let (page, offset) = buffer.page().downcast();
            (page, offset + buffer.range().start)
        } else if let Some(buffer) = buffer.downcast_ref::<<Metal as Backend>::ScratchBuffer>() {
            let (page, offset) = buffer.page().downcast();
            (page, offset + buffer.range().start)
        } else if let Some(buffer) = buffer.downcast_ref::<<Metal as Backend>::SparseBuffer>() {
            (buffer.mtl_buffer(), 0)
        } else {
            unreachable!()
        }
    }

    fn gpu_address(&self) -> u64 {
        let (buffer, offset) = self.downcast();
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
