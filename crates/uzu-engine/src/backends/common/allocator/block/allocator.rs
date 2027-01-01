use std::{num::NonZero, sync::Arc};

use parking_lot::Mutex;

use crate::backends::common::allocator::block::{
    BlockAllocation, allocation,
    region::{DUMMY_REGION, Region},
};

const REGION_ALIGNMENT: usize = 64;

const SECOND_LEVEL_INDEX_BITS: usize = 3;
const SECOND_LEVEL_COUNT: usize = 1 << SECOND_LEVEL_INDEX_BITS;
const FIRST_LEVEL_COUNT: usize = u64::BITS as usize;
const FREE_LIST_COUNT: usize = FIRST_LEVEL_COUNT * SECOND_LEVEL_COUNT;

struct State<T> {
    regions: Vec<Region<T>>,
    recycled_region_slots: Vec<usize>,

    free_list_heads: [usize; FREE_LIST_COUNT],
    first_level_bitmap: u64,
    second_level_bitmaps: [u8; FIRST_LEVEL_COUNT],

    cached_empty_bytes: usize,
}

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

        let (region_index, backing_buffer_offset, backing_buffer) = match self.take_cached_region(aligned_size) {
            Some(hit) => hit,
            None => {
                let backing_buffer_size = aligned_size.max(self.min_backing_buffer_size);
                let backing_buffer = Arc::new(upstream(backing_buffer_size)?);

                let mut state = self.state.lock();
                let region_index = state.insert_region(0, backing_buffer_size, DUMMY_REGION, DUMMY_REGION);
                state.split_trailing_free_space(region_index, aligned_size, &backing_buffer);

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

    fn take_cached_region(
        &self,
        needed_size: usize,
    ) -> Option<(usize, usize, Arc<T>)> {
        let mut state = self.state.lock();

        if needed_size > self.min_backing_buffer_size {
            let mut candidate = state.regions[DUMMY_REGION].previous_empty_backing_buffer;
            while candidate != DUMMY_REGION {
                if state.regions[candidate].size == needed_size {
                    state.remove_empty_backing_buffer(candidate);
                    let backing_buffer = state.regions[candidate].backing_buffer_when_free.take().unwrap();
                    return Some((candidate, 0, backing_buffer));
                }
                candidate = state.regions[candidate].previous_empty_backing_buffer;
            }
            return None;
        }

        let region_index = state.find_free_region(needed_size)?;
        let backing_buffer = state.unlink_from_free_list(region_index);

        if state.is_whole_backing_buffer(region_index) {
            state.remove_empty_backing_buffer(region_index);
        }

        state.split_trailing_free_space(region_index, needed_size, &backing_buffer);

        let backing_buffer_offset = state.regions[region_index].backing_buffer_offset;
        Some((region_index, backing_buffer_offset, backing_buffer))
    }
}

pub fn free<T>(
    allocator: &BlockAllocator<T>,
    mut region_index: usize,
    backing_buffer: &Arc<T>,
) {
    let mut state = allocator.state.lock();

    let left_neighbor = state.regions[region_index].previous_in_backing_buffer;
    let right_neighbor = state.regions[region_index].next_in_backing_buffer;

    if state.regions[right_neighbor].backing_buffer_when_free.is_some() {
        state.unlink_from_free_list(right_neighbor);
        state.merge_adjacent_regions(region_index, right_neighbor);
    }

    if state.regions[left_neighbor].backing_buffer_when_free.is_some() {
        state.unlink_from_free_list(left_neighbor);
        state.merge_adjacent_regions(left_neighbor, region_index);
        region_index = left_neighbor;
    }

    if !state.is_whole_backing_buffer(region_index) {
        state.link_into_free_list(region_index, backing_buffer.clone());
        return;
    }

    let backing_buffer_size = state.regions[region_index].size;
    if backing_buffer_size > allocator.max_empty_bytes {
        state.recycled_region_slots.push(region_index);
        return;
    }

    if backing_buffer_size <= allocator.min_backing_buffer_size {
        state.link_into_free_list(region_index, backing_buffer.clone());
    } else {
        state.regions[region_index].backing_buffer_when_free = Some(backing_buffer.clone());
    }
    state.push_empty_backing_buffer(region_index);

    let mut evicted_backing_buffers = Vec::new();
    while state.cached_empty_bytes > allocator.max_empty_bytes {
        let oldest_empty_backing_buffer = state.regions[DUMMY_REGION].next_empty_backing_buffer;
        state.remove_empty_backing_buffer(oldest_empty_backing_buffer);

        let evicted_backing_buffer =
            if state.regions[oldest_empty_backing_buffer].size <= allocator.min_backing_buffer_size {
                state.unlink_from_free_list(oldest_empty_backing_buffer)
            } else {
                state.regions[oldest_empty_backing_buffer].backing_buffer_when_free.take().unwrap()
            };

        evicted_backing_buffers.push(evicted_backing_buffer);
        state.recycled_region_slots.push(oldest_empty_backing_buffer);
    }

    drop(state);
    drop(evicted_backing_buffers);
}

impl<T> State<T> {
    fn new() -> Self {
        let mut state = Self {
            regions: Vec::new(),
            recycled_region_slots: Vec::new(),
            free_list_heads: [DUMMY_REGION; FREE_LIST_COUNT],
            first_level_bitmap: 0,
            second_level_bitmaps: [0; FIRST_LEVEL_COUNT],
            cached_empty_bytes: 0,
        };
        state.insert_region(0, 0, DUMMY_REGION, DUMMY_REGION);
        state
    }

    fn insert_region(
        &mut self,
        backing_buffer_offset: usize,
        size: usize,
        previous_in_backing_buffer: usize,
        next_in_backing_buffer: usize,
    ) -> usize {
        let region = Region {
            backing_buffer_when_free: None,
            backing_buffer_offset,
            size,
            previous_in_backing_buffer,
            next_in_backing_buffer,
            previous_in_free_list: DUMMY_REGION,
            next_in_free_list: DUMMY_REGION,
            previous_empty_backing_buffer: DUMMY_REGION,
            next_empty_backing_buffer: DUMMY_REGION,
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

    fn is_whole_backing_buffer(
        &self,
        region_index: usize,
    ) -> bool {
        let region = &self.regions[region_index];
        region.previous_in_backing_buffer == DUMMY_REGION && region.next_in_backing_buffer == DUMMY_REGION
    }

    fn link_into_free_list(
        &mut self,
        region_index: usize,
        backing_buffer: Arc<T>,
    ) {
        let list_index = free_list_index(self.regions[region_index].size);
        let first_level_index = list_index >> SECOND_LEVEL_INDEX_BITS;
        let second_level_index = list_index & (SECOND_LEVEL_COUNT - 1);

        let old_head = std::mem::replace(&mut self.free_list_heads[list_index], region_index);
        self.regions[old_head].previous_in_free_list = region_index;
        self.regions[region_index].backing_buffer_when_free = Some(backing_buffer);
        self.regions[region_index].previous_in_free_list = DUMMY_REGION;
        self.regions[region_index].next_in_free_list = old_head;

        self.first_level_bitmap |= 1u64 << first_level_index;
        self.second_level_bitmaps[first_level_index] |= 1u8 << second_level_index;
    }

    fn unlink_from_free_list(
        &mut self,
        region_index: usize,
    ) -> Arc<T> {
        let Region {
            size,
            previous_in_free_list,
            next_in_free_list,
            ..
        } = self.regions[region_index];
        let list_index = free_list_index(size);
        let first_level_index = list_index >> SECOND_LEVEL_INDEX_BITS;
        let second_level_index = list_index & (SECOND_LEVEL_COUNT - 1);

        self.regions[previous_in_free_list].next_in_free_list = next_in_free_list;
        self.regions[next_in_free_list].previous_in_free_list = previous_in_free_list;
        if self.free_list_heads[list_index] == region_index {
            self.free_list_heads[list_index] = next_in_free_list;
        }

        if self.free_list_heads[list_index] == DUMMY_REGION {
            self.second_level_bitmaps[first_level_index] &= !(1u8 << second_level_index);
            if self.second_level_bitmaps[first_level_index] == 0 {
                self.first_level_bitmap &= !(1u64 << first_level_index);
            }
        }

        self.regions[region_index].backing_buffer_when_free.take().unwrap()
    }

    fn push_empty_backing_buffer(
        &mut self,
        region_index: usize,
    ) {
        let newest_empty_backing_buffer = self.regions[DUMMY_REGION].previous_empty_backing_buffer;

        self.regions[region_index].previous_empty_backing_buffer = newest_empty_backing_buffer;
        self.regions[region_index].next_empty_backing_buffer = DUMMY_REGION;
        self.regions[newest_empty_backing_buffer].next_empty_backing_buffer = region_index;
        self.regions[DUMMY_REGION].previous_empty_backing_buffer = region_index;

        self.cached_empty_bytes += self.regions[region_index].size;
    }

    fn remove_empty_backing_buffer(
        &mut self,
        region_index: usize,
    ) {
        let Region {
            size,
            previous_empty_backing_buffer,
            next_empty_backing_buffer,
            ..
        } = self.regions[region_index];

        self.regions[previous_empty_backing_buffer].next_empty_backing_buffer = next_empty_backing_buffer;
        self.regions[next_empty_backing_buffer].previous_empty_backing_buffer = previous_empty_backing_buffer;

        self.regions[region_index].previous_empty_backing_buffer = DUMMY_REGION;
        self.regions[region_index].next_empty_backing_buffer = DUMMY_REGION;
        self.cached_empty_bytes -= size;
    }

    fn split_trailing_free_space(
        &mut self,
        region_index: usize,
        needed_size: usize,
        backing_buffer: &Arc<T>,
    ) {
        let Region {
            backing_buffer_offset,
            size: region_size,
            next_in_backing_buffer,
            ..
        } = self.regions[region_index];
        if region_size <= needed_size {
            return;
        }

        let remainder_offset = backing_buffer_offset + needed_size;
        let remainder_size = region_size - needed_size;
        let remainder_index =
            self.insert_region(remainder_offset, remainder_size, region_index, next_in_backing_buffer);

        self.regions[next_in_backing_buffer].previous_in_backing_buffer = remainder_index;
        self.regions[region_index].size = needed_size;
        self.regions[region_index].next_in_backing_buffer = remainder_index;

        self.link_into_free_list(remainder_index, backing_buffer.clone());
    }

    fn find_free_region(
        &self,
        needed_size: usize,
    ) -> Option<usize> {
        let own_list_index = free_list_index(needed_size);
        let own_head = self.free_list_heads[own_list_index];
        if self.regions[own_head].size >= needed_size {
            return Some(own_head);
        }

        let search_list_index = own_list_index + 1;
        let search_first_level_index = search_list_index >> SECOND_LEVEL_INDEX_BITS;
        let search_second_level_index = search_list_index & (SECOND_LEVEL_COUNT - 1);

        let available_second_levels =
            self.second_level_bitmaps[search_first_level_index] & (!0u8 << search_second_level_index);
        let chosen_list_index = if available_second_levels != 0 {
            (search_first_level_index << SECOND_LEVEL_INDEX_BITS) | available_second_levels.trailing_zeros() as usize
        } else {
            let higher_first_levels = self.first_level_bitmap & (!1u64 << search_first_level_index);
            let next_first_level_index = NonZero::new(higher_first_levels)?.trailing_zeros() as usize;
            let lowest_second_level_index = self.second_level_bitmaps[next_first_level_index].trailing_zeros() as usize;

            (next_first_level_index << SECOND_LEVEL_INDEX_BITS) | lowest_second_level_index
        };

        Some(self.free_list_heads[chosen_list_index])
    }

    fn merge_adjacent_regions(
        &mut self,
        left_index: usize,
        right_index: usize,
    ) {
        let Region {
            size: right_size,
            next_in_backing_buffer: right_next_in_backing_buffer,
            ..
        } = self.regions[right_index];

        self.regions[left_index].size += right_size;
        self.regions[left_index].next_in_backing_buffer = right_next_in_backing_buffer;
        self.regions[right_next_in_backing_buffer].previous_in_backing_buffer = left_index;

        self.recycled_region_slots.push(right_index);
    }
}

fn free_list_index(size: usize) -> usize {
    let step_shift = size.ilog2() as usize - SECOND_LEVEL_INDEX_BITS;
    let first_level_index = step_shift + 1;
    let second_level_index = (size >> step_shift) & (SECOND_LEVEL_COUNT - 1);

    (first_level_index << SECOND_LEVEL_INDEX_BITS) | second_level_index
}

#[cfg(test)]
#[path = "../../../../../unit/backends/common/allocator/block_allocator_test.rs"]
mod block_allocator_test;
#[cfg(test)]
#[path = "../../../../../unit/backends/common/allocator/free_list_index_test.rs"]
mod tests;
