use std::{convert::Infallible, sync::Arc};

use rand::{RngExt, SeedableRng, rngs::SmallRng};
use uzu_engine_macros::uzu_test;

use super::{BlockAllocator, REGION_ALIGNMENT};
use crate::backends::common::allocator::block::{
    BlockAllocation,
    region::DUMMY_REGION,
    state::{FREE_LIST_COUNT, SECOND_LEVEL_COUNT, SECOND_LEVEL_INDEX_BITS, free_list_index},
};

struct Backing {
    id: usize,
    size: usize,
}

fn check_live_blocks(live: &[BlockAllocation<Backing>]) {
    let mut ranges: Vec<_> = live.iter().map(|block| (block.backing_buffer().id, block.range())).collect();
    ranges.sort_by_key(|(id, range)| (*id, range.start));
    for block in live {
        let range = block.range();
        assert!(range.start.is_multiple_of(REGION_ALIGNMENT));
        assert!(range.end <= block.backing_buffer().size, "block past the end of its buffer");
    }
    for pair in ranges.windows(2) {
        assert!(pair[0].0 != pair[1].0 || pair[0].1.end <= pair[1].1.start, "live blocks overlap: {pair:?}");
    }
}

/// The regions of every backing buffer tile it without gaps, and the free lists hold exactly the free ones.
fn check_regions(
    allocator: &BlockAllocator<Backing>,
    live_count: usize,
) {
    let state = allocator.state.lock();
    let is_slot_used = |index: &usize| !state.recycled_region_slots.contains(index);
    let used: Vec<usize> = (1..state.regions.len()).filter(is_slot_used).collect();
    let is_free = |index: usize| state.regions[index].backing_buffer_when_free.is_some();

    assert_eq!(used.iter().filter(|&&index| !is_free(index)).count(), live_count);
    for &index in &used {
        let region = &state.regions[index];
        assert!(region.size > 0);
        if region.previous_in_backing_buffer == DUMMY_REGION {
            assert_eq!(region.backing_buffer_offset, 0);
        }
        let next = region.next_in_backing_buffer;
        if next != DUMMY_REGION {
            assert_eq!(state.regions[next].previous_in_backing_buffer, index);
            assert_eq!(state.regions[next].backing_buffer_offset, region.backing_buffer_offset + region.size);
            assert!(!(is_free(index) && is_free(next)), "free neighbours were not merged");
        } else if let Some(backing) = &region.backing_buffer_when_free {
            assert_eq!(region.backing_buffer_offset + region.size, backing.size);
        }
    }

    let mut listed = 0;
    for list_index in 0..FREE_LIST_COUNT {
        let mut index = state.free_list_heads[list_index];
        let bit = state.second_level_bitmaps[list_index >> SECOND_LEVEL_INDEX_BITS]
            & (1 << (list_index & (SECOND_LEVEL_COUNT - 1)));
        assert_eq!(index != DUMMY_REGION, bit != 0);
        while index != DUMMY_REGION {
            assert!(is_free(index) && is_slot_used(&index));
            assert_eq!(free_list_index(state.regions[index].size), list_index);
            listed += 1;
            index = state.regions[index].next_in_free_list;
        }
    }
    // Empty buffers above the minimum size are cached outside the free lists.
    let oversized =
        |index: &&usize| is_free(**index) && state.regions[**index].size > allocator.min_backing_buffer_size;
    assert_eq!(listed + used.iter().filter(oversized).count(), used.iter().filter(|&&index| is_free(index)).count());

    let empty = |index: &&usize| is_free(**index) && state.is_whole_backing_buffer(**index);
    assert_eq!(
        state.cached_empty_bytes,
        used.iter().filter(empty).map(|&index| state.regions[index].size).sum::<usize>()
    );
    assert!(state.cached_empty_bytes <= allocator.max_empty_bytes);
}

#[uzu_test]
fn live_blocks_never_overlap() {
    for seed in 0..32 {
        let mut rng = SmallRng::seed_from_u64(seed);
        let min_size = REGION_ALIGNMENT << rng.random_range(0..8);
        let allocator = BlockAllocator::new(min_size, rng.random_range(0..8_usize) * min_size);
        let mut live: Vec<BlockAllocation<Backing>> = Vec::new();
        let mut buffers = 0;
        for _ in 0..1000 {
            if live.is_empty() || rng.random_range(0..100) < 55 {
                let max_size = if rng.random_range(0..8) == 0 {
                    3 * min_size
                } else {
                    min_size
                };
                let size = rng.random_range(1..=max_size);
                let block = allocator.allocate(size, |size| {
                    buffers += 1;
                    Ok::<_, Infallible>(Backing {
                        id: buffers,
                        size,
                    })
                });
                let Ok(block) = block;
                assert_eq!(block.range().iter().len(), size);
                live.push(block);
            } else {
                let index = rng.random_range(0..live.len());
                drop(live.swap_remove(index));
            }
            check_live_blocks(&live);
            check_regions(&allocator, live.len());
        }
        live.clear();
        check_regions(&allocator, 0);
        assert_eq!(Arc::strong_count(&allocator), 1);
    }
}
