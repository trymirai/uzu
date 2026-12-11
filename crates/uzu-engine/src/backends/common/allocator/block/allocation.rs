use std::{os::raw::c_void, ptr::NonNull, range::Range, sync::Arc};

use crate::backends::common::{
    Buffer, CpuBuffer, GpuBuffer,
    allocator::block::{BlockAllocator, allocator},
};

pub struct BlockAllocation<T> {
    allocator: Arc<BlockAllocator<T>>,
    page: Arc<T>,
    region_index: usize,
    byte_range: Range<usize>,
}

pub fn new<T>(
    allocator: Arc<BlockAllocator<T>>,
    page: Arc<T>,
    region_index: usize,
    byte_range: Range<usize>,
) -> BlockAllocation<T> {
    BlockAllocation {
        allocator,
        page,
        region_index,
        byte_range,
    }
}

#[cfg(test)]
pub fn parts<T>(allocation: &BlockAllocation<T>) -> (usize, &Arc<T>) {
    (allocation.region_index, &allocation.page)
}

impl<T> BlockAllocation<T> {
    pub fn page(&self) -> &T {
        &self.page
    }

    pub fn range(&self) -> Range<usize> {
        self.byte_range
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
        unsafe { self.page().cpu_ptr().byte_add(self.range().start) }
    }
}

impl<T> Drop for BlockAllocation<T> {
    fn drop(&mut self) {
        allocator::free(&self.allocator, self.region_index, &self.page);
    }
}
