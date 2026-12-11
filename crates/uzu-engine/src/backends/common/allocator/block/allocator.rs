use std::{num::NonZero, sync::Arc};

use parking_lot::Mutex;

use crate::backends::common::allocator::block::{
    BlockAllocation, allocation,
    region::{DUMMY_REGION, Region},
};

const REGION_ALIGNMENT: usize = 64;

const SUB_BIN_SHIFT: usize = 3;
const SUB_BINS_PER_CLASS: usize = 1 << SUB_BIN_SHIFT;
const SIZE_CLASS_COUNT: usize = u64::BITS as usize;
const BIN_COUNT: usize = SIZE_CLASS_COUNT * SUB_BINS_PER_CLASS;

struct State<T> {
    regions: Vec<Region<T>>,
    recycled_region_slots: Vec<usize>,

    bin_heads: [usize; BIN_COUNT],
    non_empty_classes: u64,
    non_empty_sub_bins: [u8; SIZE_CLASS_COUNT],

    cached_empty_bytes: usize,
}

pub struct BlockAllocator<T> {
    min_page_size: usize,
    max_empty_bytes: usize,
    state: Mutex<State<T>>,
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
            state: Mutex::new(State::new()),
        })
    }

    pub fn allocate<E>(
        self: &Arc<Self>,
        size: usize,
        create_page: impl FnOnce(usize) -> Result<T, E>,
    ) -> Result<BlockAllocation<T>, E> {
        assert!(size > 0);

        let aligned_size = size.checked_next_multiple_of(REGION_ALIGNMENT).unwrap();
        let cached_region = self.take_cached_region(aligned_size);

        let (region_index, page_offset, page) = match cached_region {
            Some(hit) => hit,
            None => {
                let page_size = aligned_size.max(self.min_page_size);
                let page = Arc::new(create_page(page_size)?);

                let mut state = self.state.lock();
                let region_index = state.insert_region(0, page_size, DUMMY_REGION, DUMMY_REGION);
                state.split_trailing_free_space(region_index, aligned_size, &page);

                (region_index, 0, page)
            },
        };

        Ok(allocation::new(self.clone(), page, region_index, (page_offset..page_offset + size).into()))
    }

    fn take_cached_region(
        &self,
        needed_size: usize,
    ) -> Option<(usize, usize, Arc<T>)> {
        let mut state = self.state.lock();

        if needed_size > self.min_page_size {
            let mut candidate = state.regions[DUMMY_REGION].previous_empty_page;
            while candidate != DUMMY_REGION {
                if state.regions[candidate].size == needed_size {
                    state.remove_empty_page(candidate);
                    let page = state.regions[candidate].page_when_free.take().unwrap();
                    return Some((candidate, 0, page));
                }
                candidate = state.regions[candidate].previous_empty_page;
            }
            return None;
        }

        let region_index = state.find_free_region(needed_size)?;
        let page = state.unlink_from_bin(region_index);

        if state.is_whole_page(region_index) {
            state.remove_empty_page(region_index);
        }

        state.split_trailing_free_space(region_index, needed_size, &page);

        let page_offset = state.regions[region_index].page_offset;
        Some((region_index, page_offset, page))
    }

    fn free_region(
        &self,
        mut region_index: usize,
        page: &Arc<T>,
    ) {
        let mut state = self.state.lock();

        let left_neighbor = state.regions[region_index].previous_on_page;
        let right_neighbor = state.regions[region_index].next_on_page;

        if state.regions[right_neighbor].page_when_free.is_some() {
            state.unlink_from_bin(right_neighbor);
            state.merge_adjacent_regions(region_index, right_neighbor);
        }

        if state.regions[left_neighbor].page_when_free.is_some() {
            state.unlink_from_bin(left_neighbor);
            state.merge_adjacent_regions(left_neighbor, region_index);
            region_index = left_neighbor;
        }

        if !state.is_whole_page(region_index) {
            state.link_into_bin(region_index, page.clone());
            return;
        }

        let page_size = state.regions[region_index].size;
        if page_size > self.max_empty_bytes {
            state.recycled_region_slots.push(region_index);
            return;
        }

        if page_size <= self.min_page_size {
            state.link_into_bin(region_index, page.clone());
        } else {
            state.regions[region_index].page_when_free = Some(page.clone());
        }
        state.push_empty_page(region_index);

        let mut evicted_pages = Vec::new();
        while state.cached_empty_bytes > self.max_empty_bytes {
            let oldest_empty = state.regions[DUMMY_REGION].next_empty_page;
            state.remove_empty_page(oldest_empty);

            let evicted_page = if state.regions[oldest_empty].size <= self.min_page_size {
                state.unlink_from_bin(oldest_empty)
            } else {
                state.regions[oldest_empty].page_when_free.take().unwrap()
            };

            evicted_pages.push(evicted_page);
            state.recycled_region_slots.push(oldest_empty);
        }

        drop(state);
        drop(evicted_pages);
    }
}

impl<T> State<T> {
    fn new() -> Self {
        let mut state = Self {
            regions: Vec::new(),
            recycled_region_slots: Vec::new(),
            bin_heads: [DUMMY_REGION; BIN_COUNT],
            non_empty_classes: 0,
            non_empty_sub_bins: [0; SIZE_CLASS_COUNT],
            cached_empty_bytes: 0,
        };
        state.insert_region(0, 0, DUMMY_REGION, DUMMY_REGION);
        state
    }

    fn insert_region(
        &mut self,
        page_offset: usize,
        size: usize,
        previous_on_page: usize,
        next_on_page: usize,
    ) -> usize {
        let region = Region {
            page_when_free: None,
            page_offset,
            size,
            previous_on_page,
            next_on_page,
            previous_in_bin: DUMMY_REGION,
            next_in_bin: DUMMY_REGION,
            previous_empty_page: DUMMY_REGION,
            next_empty_page: DUMMY_REGION,
        };

        match self.recycled_region_slots.pop() {
            Some(slot_index) => {
                self.regions[slot_index] = region;
                slot_index
            },
            None => {
                self.regions.push(region);
                self.regions.len() - 1
            },
        }
    }

    fn is_whole_page(
        &self,
        region_index: usize,
    ) -> bool {
        let region = &self.regions[region_index];
        region.previous_on_page == DUMMY_REGION && region.next_on_page == DUMMY_REGION
    }

    fn link_into_bin(
        &mut self,
        region_index: usize,
        page: Arc<T>,
    ) {
        let bin = bin_index(self.regions[region_index].size);
        let class = bin >> SUB_BIN_SHIFT;
        let sub_bin = bin & (SUB_BINS_PER_CLASS - 1);

        let old_head = std::mem::replace(&mut self.bin_heads[bin], region_index);
        self.regions[old_head].previous_in_bin = region_index;
        self.regions[region_index].page_when_free = Some(page);
        self.regions[region_index].previous_in_bin = DUMMY_REGION;
        self.regions[region_index].next_in_bin = old_head;

        self.non_empty_classes |= 1u64 << class;
        self.non_empty_sub_bins[class] |= 1u8 << sub_bin;
    }

    fn unlink_from_bin(
        &mut self,
        region_index: usize,
    ) -> Arc<T> {
        let Region {
            size,
            previous_in_bin,
            next_in_bin,
            ..
        } = self.regions[region_index];
        let bin = bin_index(size);
        let class = bin >> SUB_BIN_SHIFT;
        let sub_bin = bin & (SUB_BINS_PER_CLASS - 1);

        self.regions[previous_in_bin].next_in_bin = next_in_bin;
        self.regions[next_in_bin].previous_in_bin = previous_in_bin;
        if self.bin_heads[bin] == region_index {
            self.bin_heads[bin] = next_in_bin;
        }

        if self.bin_heads[bin] == DUMMY_REGION {
            self.non_empty_sub_bins[class] &= !(1u8 << sub_bin);
            if self.non_empty_sub_bins[class] == 0 {
                self.non_empty_classes &= !(1u64 << class);
            }
        }

        self.regions[region_index].page_when_free.take().unwrap()
    }

    fn push_empty_page(
        &mut self,
        region_index: usize,
    ) {
        let newest_empty = self.regions[DUMMY_REGION].previous_empty_page;

        self.regions[region_index].previous_empty_page = newest_empty;
        self.regions[region_index].next_empty_page = DUMMY_REGION;
        self.regions[newest_empty].next_empty_page = region_index;
        self.regions[DUMMY_REGION].previous_empty_page = region_index;

        self.cached_empty_bytes += self.regions[region_index].size;
    }

    fn remove_empty_page(
        &mut self,
        region_index: usize,
    ) {
        let Region {
            size,
            previous_empty_page,
            next_empty_page,
            ..
        } = self.regions[region_index];

        self.regions[previous_empty_page].next_empty_page = next_empty_page;
        self.regions[next_empty_page].previous_empty_page = previous_empty_page;

        self.regions[region_index].previous_empty_page = DUMMY_REGION;
        self.regions[region_index].next_empty_page = DUMMY_REGION;
        self.cached_empty_bytes -= size;
    }

    fn split_trailing_free_space(
        &mut self,
        region_index: usize,
        needed_size: usize,
        page: &Arc<T>,
    ) {
        let Region {
            page_offset,
            size: region_size,
            next_on_page,
            ..
        } = self.regions[region_index];
        if region_size <= needed_size {
            return;
        }

        let remainder_offset = page_offset + needed_size;
        let remainder_size = region_size - needed_size;
        let remainder_index = self.insert_region(remainder_offset, remainder_size, region_index, next_on_page);

        self.regions[next_on_page].previous_on_page = remainder_index;
        self.regions[region_index].size = needed_size;
        self.regions[region_index].next_on_page = remainder_index;

        self.link_into_bin(remainder_index, page.clone());
    }

    fn find_free_region(
        &self,
        needed_size: usize,
    ) -> Option<usize> {
        let own_bin = bin_index(needed_size);
        let own_head = self.bin_heads[own_bin];
        if self.regions[own_head].size >= needed_size {
            return Some(own_head);
        }

        let search_bin = bin_index(needed_size - 1) + 1;
        let search_class = search_bin >> SUB_BIN_SHIFT;
        let search_sub_bin = search_bin & (SUB_BINS_PER_CLASS - 1);

        let sub_bins_in_same_class = self.non_empty_sub_bins[search_class] & (!0u8 << search_sub_bin);
        let chosen_bin = if sub_bins_in_same_class != 0 {
            (search_class << SUB_BIN_SHIFT) | sub_bins_in_same_class.trailing_zeros() as usize
        } else {
            let classes_above = self.non_empty_classes & (!1u64 << search_class);
            let next_class = NonZero::new(classes_above)?.trailing_zeros() as usize;
            let lowest_sub_bin = self.non_empty_sub_bins[next_class].trailing_zeros() as usize;

            (next_class << SUB_BIN_SHIFT) | lowest_sub_bin
        };

        Some(self.bin_heads[chosen_bin])
    }

    fn merge_adjacent_regions(
        &mut self,
        left_index: usize,
        right_index: usize,
    ) {
        let Region {
            size: right_size,
            next_on_page: right_next_on_page,
            ..
        } = self.regions[right_index];

        self.regions[left_index].size += right_size;
        self.regions[left_index].next_on_page = right_next_on_page;
        self.regions[right_next_on_page].previous_on_page = left_index;

        self.recycled_region_slots.push(right_index);
    }
}

pub fn free<T>(
    allocator: &BlockAllocator<T>,
    region_index: usize,
    page: &Arc<T>,
) {
    allocator.free_region(region_index, page);
}

fn bin_index(size: usize) -> usize {
    let step_shift = size.ilog2() as usize - SUB_BIN_SHIFT;
    let class = step_shift + 1;
    let sub_bin = (size >> step_shift) & (SUB_BINS_PER_CLASS - 1);

    (class << SUB_BIN_SHIFT) | sub_bin
}
