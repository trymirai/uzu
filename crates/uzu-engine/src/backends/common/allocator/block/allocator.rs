use std::sync::Arc;

use parking_lot::Mutex;

use crate::backends::common::allocator::block::{BlockAllocation, allocation, state::State};

const REGION_ALIGNMENT: usize = 64;

pub struct BlockAllocator<T> {
    min_backing_buffer_size: usize,
    max_empty_bytes: usize,
    state: Mutex<State<T>>,
}

impl<T> BlockAllocator<T> {
    pub fn new(
        min_backing_buffer_size: usize,
        max_empty_bytes: usize,
    ) -> Arc<Self> {
        assert!(min_backing_buffer_size > 0 && min_backing_buffer_size.is_multiple_of(REGION_ALIGNMENT));

        Arc::new(Self {
            min_backing_buffer_size,
            max_empty_bytes,
            state: Mutex::new(State::new()),
        })
    }

    pub fn allocate<E>(
        self: &Arc<Self>,
        size: usize,
        upstream: impl FnOnce(usize) -> Result<T, E>,
    ) -> Result<BlockAllocation<T>, E> {
        assert!(size > 0);

        let aligned_size = size.next_multiple_of(REGION_ALIGNMENT);

        let hit = self.state.lock().take_cached_region(aligned_size, self.min_backing_buffer_size);
        let (region_index, backing_buffer_offset, backing_buffer) = match hit {
            Some(hit) => hit,
            None => {
                let backing_buffer_size = aligned_size.max(self.min_backing_buffer_size);
                let backing_buffer = Arc::new(upstream(backing_buffer_size)?);
                let region_index =
                    self.state.lock().insert_backing_buffer(backing_buffer_size, aligned_size, &backing_buffer);
                (region_index, 0, backing_buffer)
            },
        };

        Ok(allocation::new(
            self.clone(),
            backing_buffer,
            region_index,
            (backing_buffer_offset..backing_buffer_offset + size).into(),
        ))
    }
}

pub fn free<T>(
    allocator: &BlockAllocator<T>,
    region_index: usize,
    backing_buffer: &Arc<T>,
) {
    let mut evicted_backing_buffers = Vec::new();
    allocator.state.lock().release_region(
        region_index,
        backing_buffer,
        allocator.min_backing_buffer_size,
        allocator.max_empty_bytes,
        &mut evicted_backing_buffers,
    );
    // Outside the lock.
    drop(evicted_backing_buffers);
}

#[cfg(test)]
#[path = "../../../../../unit/backends/common/allocator/block_allocator_test.rs"]
mod tests;
