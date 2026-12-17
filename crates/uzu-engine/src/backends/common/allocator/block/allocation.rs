use std::{os::raw::c_void, ptr::NonNull, range::Range, sync::Arc};

use crate::backends::{
    Backend,
    common::{
        Buffer, CpuBuffer, GpuBuffer,
        allocator::block::{BlockAllocator, allocator},
    },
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

impl<B: Backend, T: Buffer<B>> Buffer<B> for BlockAllocation<T> {
    fn size(&self) -> usize {
        self.range().iter().len()
    }
}

impl<B: Backend, T: GpuBuffer<B>> GpuBuffer<B> for BlockAllocation<T> {}

impl<B: Backend, T: CpuBuffer<B>> CpuBuffer<B> for BlockAllocation<T> {
    fn cpu_ptr(&self) -> NonNull<c_void> {
        unsafe { self.backing_buffer().cpu_ptr().byte_add(self.range().start) }
    }
}

impl<T> Drop for BlockAllocation<T> {
    fn drop(&mut self) {
        allocator::free(&self.allocator, self.region_index, &self.backing_buffer);
    }
}
