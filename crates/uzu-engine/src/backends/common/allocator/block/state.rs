use std::sync::Arc;

use crate::backends::common::allocator::block::region::{DUMMY_REGION, Region};

pub const SECOND_LEVEL_INDEX_BITS: usize = 3;
pub const SECOND_LEVEL_COUNT: usize = 1 << SECOND_LEVEL_INDEX_BITS;
pub const FIRST_LEVEL_COUNT: usize = u64::BITS as usize;
pub const FREE_LIST_COUNT: usize = FIRST_LEVEL_COUNT * SECOND_LEVEL_COUNT;

/// The bookkeeping of `BlockAllocator`, separate from its lock so that it can be translated to Lean.
pub struct State<T> {
    pub regions: Vec<Region<T>>,
    pub recycled_region_slots: Vec<usize>,

    pub free_list_heads: [usize; FREE_LIST_COUNT],
    pub first_level_bitmap: u64,
    pub second_level_bitmaps: [u8; FIRST_LEVEL_COUNT],

    pub cached_empty_bytes: usize,
}

impl<T> State<T> {
    pub fn new() -> Self {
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

    /// The index, offset and backing buffer of a region of `needed_size` bytes, if a cached backing buffer has room.
    pub fn take_cached_region(
        &mut self,
        needed_size: usize,
        min_backing_buffer_size: usize,
    ) -> Option<(usize, usize, Arc<T>)> {
        if needed_size > min_backing_buffer_size {
            let region_index = self.find_empty_backing_buffer(needed_size);
            if region_index == DUMMY_REGION {
                return None;
            }
            self.remove_empty_backing_buffer(region_index);
            let backing_buffer = self.regions[region_index].backing_buffer_when_free.take().unwrap();
            return Some((region_index, 0, backing_buffer));
        }

        let region_index = self.find_free_region(needed_size);
        if region_index == DUMMY_REGION {
            return None;
        }
        let backing_buffer = self.unlink_from_free_list(region_index);

        if self.is_whole_backing_buffer(region_index) {
            self.remove_empty_backing_buffer(region_index);
        }

        self.split_trailing_free_space(region_index, needed_size, &backing_buffer);

        let backing_buffer_offset = self.regions[region_index].backing_buffer_offset;
        Some((region_index, backing_buffer_offset, backing_buffer))
    }

    /// Adds a new backing buffer and returns the region of its first `needed_size` bytes.
    pub fn insert_backing_buffer(
        &mut self,
        backing_buffer_size: usize,
        needed_size: usize,
        backing_buffer: &Arc<T>,
    ) -> usize {
        let region_index = self.insert_region(0, backing_buffer_size, DUMMY_REGION, DUMMY_REGION);
        self.split_trailing_free_space(region_index, needed_size, backing_buffer);
        region_index
    }

    pub fn release_region(
        &mut self,
        mut region_index: usize,
        backing_buffer: &Arc<T>,
        min_backing_buffer_size: usize,
        max_empty_bytes: usize,
        evicted_backing_buffers: &mut Vec<Arc<T>>,
    ) {
        let left_neighbor = self.regions[region_index].previous_in_backing_buffer;
        let right_neighbor = self.regions[region_index].next_in_backing_buffer;

        if self.regions[right_neighbor].backing_buffer_when_free.is_some() {
            self.unlink_from_free_list(right_neighbor);
            self.merge_adjacent_regions(region_index, right_neighbor);
        }

        if self.regions[left_neighbor].backing_buffer_when_free.is_some() {
            self.unlink_from_free_list(left_neighbor);
            self.merge_adjacent_regions(left_neighbor, region_index);
            region_index = left_neighbor;
        }

        if !self.is_whole_backing_buffer(region_index) {
            self.link_into_free_list(region_index, backing_buffer.clone());
            return;
        }

        let backing_buffer_size = self.regions[region_index].size;
        if backing_buffer_size > max_empty_bytes {
            self.recycled_region_slots.push(region_index);
            return;
        }

        if backing_buffer_size <= min_backing_buffer_size {
            self.link_into_free_list(region_index, backing_buffer.clone());
        } else {
            self.regions[region_index].backing_buffer_when_free = Some(backing_buffer.clone());
        }
        self.push_empty_backing_buffer(region_index);
        self.evict_empty_backing_buffers(min_backing_buffer_size, max_empty_bytes, evicted_backing_buffers);
    }

    /// Takes out the longest unused empty backing buffers until the rest fit in `max_empty_bytes`.
    fn evict_empty_backing_buffers(
        &mut self,
        min_backing_buffer_size: usize,
        max_empty_bytes: usize,
        evicted_backing_buffers: &mut Vec<Arc<T>>,
    ) {
        while self.cached_empty_bytes > max_empty_bytes {
            let oldest_empty_backing_buffer = self.regions[DUMMY_REGION].next_empty_backing_buffer;
            self.remove_empty_backing_buffer(oldest_empty_backing_buffer);

            let evicted_backing_buffer = if self.regions[oldest_empty_backing_buffer].size <= min_backing_buffer_size {
                self.unlink_from_free_list(oldest_empty_backing_buffer)
            } else {
                self.regions[oldest_empty_backing_buffer].backing_buffer_when_free.take().unwrap()
            };

            evicted_backing_buffers.push(evicted_backing_buffer);
            self.recycled_region_slots.push(oldest_empty_backing_buffer);
        }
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

    pub fn is_whole_backing_buffer(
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

        let old_head = self.free_list_heads[list_index];
        self.free_list_heads[list_index] = region_index;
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

    /// The region of the most recently emptied backing buffer of exactly `size` bytes, or `DUMMY_REGION`.
    fn find_empty_backing_buffer(
        &self,
        size: usize,
    ) -> usize {
        let mut candidate = self.regions[DUMMY_REGION].previous_empty_backing_buffer;
        while candidate != DUMMY_REGION && self.regions[candidate].size != size {
            candidate = self.regions[candidate].previous_empty_backing_buffer;
        }
        candidate
    }

    /// The index of a free region of at least `needed_size` bytes, or `DUMMY_REGION`.
    fn find_free_region(
        &self,
        needed_size: usize,
    ) -> usize {
        let own_list_index = free_list_index(needed_size);
        let own_head = self.free_list_heads[own_list_index];
        if self.regions[own_head].size >= needed_size {
            return own_head;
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
            if higher_first_levels == 0 {
                return DUMMY_REGION;
            }
            let next_first_level_index = higher_first_levels.trailing_zeros() as usize;
            let lowest_second_level_index = self.second_level_bitmaps[next_first_level_index].trailing_zeros() as usize;

            (next_first_level_index << SECOND_LEVEL_INDEX_BITS) | lowest_second_level_index
        };

        self.free_list_heads[chosen_list_index]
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

pub fn free_list_index(size: usize) -> usize {
    let step_shift = size.ilog2() as usize - SECOND_LEVEL_INDEX_BITS;
    let first_level_index = step_shift + 1;
    let second_level_index = (size >> step_shift) & (SECOND_LEVEL_COUNT - 1);

    (first_level_index << SECOND_LEVEL_INDEX_BITS) | second_level_index
}

#[cfg(test)]
#[path = "../../../../../unit/backends/common/allocator/free_list_index_test.rs"]
mod tests;
