use std::sync::Arc;

use parking_lot::Mutex;

use crate::backends::common::allocator::block::{BlockAllocation, allocation, region::DUMMY_REGION, tlsf::Tlsf};

pub const REGION_ALIGNMENT: usize = 64;

pub struct BlockAllocator<T> {
    min_page_size: usize,
    max_empty_bytes: usize,
    tlsf: Mutex<Tlsf<T>>,
}

impl<T> BlockAllocator<T> {
    pub fn new(
        min_page_size: usize,
        max_empty_bytes: usize,
    ) -> Arc<Self> {
        assert!(min_page_size > 0 && min_page_size.is_multiple_of(REGION_ALIGNMENT));

        Arc::new(Self {
            min_page_size,
            max_empty_bytes,
            tlsf: Mutex::new(Tlsf::new()),
        })
    }

    pub fn allocate<E>(
        self: &Arc<Self>,
        size: usize,
        create_page: impl FnOnce(usize) -> Result<T, E>,
    ) -> Result<BlockAllocation<T>, E> {
        assert!(size > 0);

        let aligned_size = size.checked_next_multiple_of(REGION_ALIGNMENT).unwrap();
        let cached_region = self.tlsf.lock().take(aligned_size, self.min_page_size);

        let (region_index, page_offset, page) = match cached_region {
            Some(hit) => hit,
            None => {
                let page_size = aligned_size.max(self.min_page_size);
                let page = Arc::new(create_page(page_size)?);

                let mut tlsf = self.tlsf.lock();
                let region_index = tlsf.insert_region(0, page_size, DUMMY_REGION, DUMMY_REGION);
                tlsf.split_trailing_free_space(region_index, aligned_size, &page);

                (region_index, 0, page)
            },
        };

        Ok(allocation::new(self.clone(), page, region_index, (page_offset..page_offset + size).into()))
    }
}

pub fn free<T>(
    allocator: &BlockAllocator<T>,
    region_index: usize,
    page: &Arc<T>,
) {
    let mut tlsf = allocator.tlsf.lock();
    let evicted_pages = tlsf.free(region_index, page, allocator.min_page_size, allocator.max_empty_bytes);
    drop(tlsf);

    drop(evicted_pages);
}

#[cfg(test)]
#[path = "../../../../../unit/backends/common/block_test.rs"]
mod tests;
