use std::{os::raw::c_void, ptr::NonNull, range::Range, sync::Arc};

use crate::backends::common::{
    Buffer, CpuBuffer, GpuBuffer,
    allocator::block::{BlockAllocator, allocator},
};

pub struct BlockAllocation<T> {
    allocator: Arc<BlockAllocator<T>>,
    backing_buffer: Arc<T>,
    region_index: usize,
    range: Range<usize>,
}

pub fn new<T>(
    allocator: Arc<BlockAllocator<T>>,
    backing_buffer: Arc<T>,
    region_index: usize,
    range: Range<usize>,
) -> BlockAllocation<T> {
    BlockAllocation {
        allocator,
        backing_buffer,
        region_index,
        range,
    }
}

impl<T> BlockAllocation<T> {
    pub fn backing_buffer(&self) -> &T {
        &self.backing_buffer
    }

    pub fn range(&self) -> Range<usize> {
        self.range
    }
}

impl<T: Buffer> Buffer for BlockAllocation<T> {
    type Backend = T::Backend;

    fn size(&self) -> usize {
        self.range().iter().len()
    }
}

impl<T: GpuBuffer> GpuBuffer for BlockAllocation<T> {}

impl<T: CpuBuffer> CpuBuffer for BlockAllocation<T> {
    fn cpu_ptr(&self) -> NonNull<c_void> {
        unsafe { self.backing_buffer().cpu_ptr().byte_add(self.range().start) }
    }
}

impl<T> Drop for BlockAllocation<T> {
    fn drop(&mut self) {
        allocator::free(&self.allocator, self.region_index, &self.backing_buffer);
    }
}
