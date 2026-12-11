use std::{
    collections::{HashMap, HashSet},
    convert::Infallible,
    sync::{
        Arc, Weak,
        atomic::{AtomicUsize, Ordering},
    },
    thread,
    time::Duration,
};

use proptest::{arbitrary::any, collection::vec, prop_oneof, proptest, sample::Index};
use uzu_engine_macros::uzu_test;

use crate::backends::common::allocator::block::{
    BlockAllocation, BlockAllocator, allocation, allocator::REGION_ALIGNMENT, region::DUMMY_REGION, tlsf::bin_index,
};

const PAGE_SIZE: usize = 4096;

struct Page {
    size: usize,
    live_pages: Arc<AtomicUsize>,
    allocator: Weak<BlockAllocator<Self>>,
}

impl Drop for Page {
    fn drop(&mut self) {
        if let Some(allocator) = self.allocator.upgrade() {
            assert!(allocator.tlsf.try_lock_for(Duration::from_millis(500)).is_some());
        }
        self.live_pages.fetch_sub(1, Ordering::Relaxed);
    }
}

fn allocate(
    allocator: &Arc<BlockAllocator<Page>>,
    live_pages: &Arc<AtomicUsize>,
    size: usize,
) -> BlockAllocation<Page> {
    allocator
        .allocate(size, |size| {
            live_pages.fetch_add(1, Ordering::Relaxed);
            Ok::<_, Infallible>(Page {
                size,
                live_pages: live_pages.clone(),
                allocator: Arc::downgrade(allocator),
            })
        })
        .unwrap()
}

fn check(
    allocator: &BlockAllocator<Page>,
    live: &[BlockAllocation<Page>],
    live_pages: &AtomicUsize,
) {
    let tlsf = allocator.tlsf.lock();
    let vacant = tlsf.recycled_region_slots.iter().copied().collect::<HashSet<_>>();
    assert_eq!(vacant.len(), tlsf.recycled_region_slots.len());
    assert!(!vacant.contains(&DUMMY_REGION));
    assert!(tlsf.regions[DUMMY_REGION].page_when_free.is_none());
    assert_eq!(tlsf.regions[DUMMY_REGION].page_offset, 0);
    assert_eq!(tlsf.regions[DUMMY_REGION].size, 0);
    assert!(vacant.iter().all(|&index| tlsf.regions[index].page_when_free.is_none()));

    let mut pages = HashMap::new();
    for allocation in live {
        let (region_index, page) = allocation::parts(allocation);
        let region = &tlsf.regions[region_index];
        assert!(region.page_when_free.is_none());
        assert_eq!(region.page_offset, allocation.range().start);
        assert_eq!(region.size, allocation.range().iter().len().next_multiple_of(REGION_ALIGNMENT));
        pages.insert(region_index, page);
    }
    assert_eq!(pages.len(), live.len());
    for (index, region) in tlsf.regions.iter().enumerate() {
        if let Some(page) = &region.page_when_free {
            pages.insert(index, page);
        }
    }

    let mut chains = 0;
    let mut reachable = 0;
    let mut binned_free_regions = 0;
    let mut expected_empty = HashSet::new();
    for (head, head_region) in tlsf.regions.iter().enumerate().skip(1) {
        if vacant.contains(&head) || head_region.page_offset != 0 {
            continue;
        }
        let page = pages[&head];
        let mut current = head;
        let mut previous = DUMMY_REGION;
        let mut end = 0;
        let mut previous_is_free = false;
        let mut has_used = false;
        while current != DUMMY_REGION {
            let region = &tlsf.regions[current];
            let is_free = region.page_when_free.is_some();
            assert!(Arc::ptr_eq(pages[&current], page));
            assert_eq!(region.page_offset, end);
            assert_eq!(region.previous_on_page, previous);
            assert!(region.size > 0 && region.size.is_multiple_of(REGION_ALIGNMENT));
            assert!(!(is_free && previous_is_free));
            reachable += 1;
            if is_free && region.size <= allocator.min_page_size {
                binned_free_regions += 1;
            }
            has_used |= !is_free;
            assert!(reachable < tlsf.regions.len());
            previous = current;
            end += region.size;
            previous_is_free = is_free;
            current = region.next_on_page;
        }
        assert_eq!(end, page.size);
        if !has_used {
            assert_eq!(head_region.previous_on_page, DUMMY_REGION);
            assert_eq!(head_region.next_on_page, DUMMY_REGION);
            assert!(head_region.page_when_free.is_some());
            expected_empty.insert(head);
        }
        chains += 1;
    }
    assert_eq!(reachable + vacant.len(), tlsf.regions.len() - 1);
    assert_eq!(pages.len(), reachable);
    assert_eq!(chains, live_pages.load(Ordering::Relaxed));

    let mut listed = 0;
    for (slot_bin_index, &head) in tlsf.bin_heads.iter().enumerate() {
        assert_eq!(tlsf.non_empty_sub_bins[slot_bin_index >> 3] >> (slot_bin_index & 7) & 1 == 1, head != DUMMY_REGION);
        let mut current = head;
        let mut previous = DUMMY_REGION;
        while current != DUMMY_REGION {
            let region = &tlsf.regions[current];
            assert!(region.page_when_free.is_some());
            assert!(region.size <= allocator.min_page_size);
            assert_eq!(bin_index(region.size), slot_bin_index);
            assert_eq!(region.previous_in_bin, previous);
            listed += 1;
            assert!(listed <= binned_free_regions);
            previous = current;
            current = region.next_in_bin;
        }
    }
    assert_eq!(listed, binned_free_regions);
    for (class, &sub_bins) in tlsf.non_empty_sub_bins.iter().enumerate() {
        assert_eq!(tlsf.non_empty_classes >> class & 1 == 1, sub_bins != 0);
    }

    let mut visited_empty = HashSet::new();
    let mut current = tlsf.regions[DUMMY_REGION].next_empty_page;
    let mut previous = DUMMY_REGION;
    let mut empty_sum = 0;
    while current != DUMMY_REGION {
        assert!(visited_empty.insert(current));
        let region = &tlsf.regions[current];
        assert_eq!(region.previous_empty_page, previous);
        assert!(region.page_when_free.is_some());
        assert_eq!(region.previous_on_page, DUMMY_REGION);
        assert_eq!(region.next_on_page, DUMMY_REGION);
        assert!(region.size >= allocator.min_page_size && region.size <= allocator.max_empty_bytes);
        empty_sum += region.size;
        previous = current;
        current = region.next_empty_page;
    }
    assert_eq!(tlsf.regions[DUMMY_REGION].previous_empty_page, previous);
    assert_eq!(visited_empty, expected_empty);
    assert_eq!(empty_sum, tlsf.cached_empty_bytes);
    assert!(tlsf.cached_empty_bytes <= allocator.max_empty_bytes);
    for (index, region) in tlsf.regions.iter().enumerate().skip(1) {
        if !visited_empty.contains(&index) {
            assert_eq!(region.previous_empty_page, DUMMY_REGION);
            assert_eq!(region.next_empty_page, DUMMY_REGION);
        }
    }
}

#[uzu_test]
fn random_traces_keep_invariants() {
    let sizes = prop_oneof![1..128usize, 1..PAGE_SIZE, PAGE_SIZE..=4 * PAGE_SIZE, 4 * PAGE_SIZE + 1..6 * PAGE_SIZE];
    proptest!(|(max_empty_pages in 0..=4usize, trace in vec((sizes, any::<Index>(), any::<bool>()), 1..200))| {
        let live_pages = Arc::new(AtomicUsize::new(0));
        let allocator = BlockAllocator::new(PAGE_SIZE, max_empty_pages * PAGE_SIZE);
        let mut live = Vec::new();
        for (size, index, is_allocation) in trace {
            if is_allocation || live.is_empty() {
                live.push(allocate(&allocator, &live_pages, size));
            } else {
                live.swap_remove(index.index(live.len()));
            }
            check(&allocator, &live, &live_pages);
        }
        live.clear();
        check(&allocator, &live, &live_pages);
        drop(allocator);
        assert_eq!(live_pages.load(Ordering::Relaxed), 0);
    });
}

#[uzu_test]
fn freed_sub_block_and_off_boundary_blocks_reuse_without_new_page() {
    let live_pages = Arc::new(AtomicUsize::new(0));
    let allocator = BlockAllocator::new(PAGE_SIZE, PAGE_SIZE);
    let mut live = [100, 256, 256].map(|size| allocate(&allocator, &live_pages, size)).into_iter().collect::<Vec<_>>();
    let start = live.remove(1).range().start;
    live.push(allocate(&allocator, &live_pages, 256));
    assert_eq!(live[2].range().start, start);
    assert_eq!(live_pages.load(Ordering::Relaxed), 1);
    live.clear();

    let pin = allocate(&allocator, &live_pages, 64);
    let mid = allocate(&allocator, &live_pages, 2112);
    let guard = allocate(&allocator, &live_pages, 64);
    let mid_start = mid.range().start;
    drop(mid);
    let reused_mid = allocate(&allocator, &live_pages, 2112);
    assert_eq!(reused_mid.range().start, mid_start);
    assert_eq!(live_pages.load(Ordering::Relaxed), 1);
    drop(pin);
    drop(guard);
    drop(reused_mid);
    drop(allocator);
    assert_eq!(live_pages.load(Ordering::Relaxed), 0);

    let oversized = BlockAllocator::new(PAGE_SIZE, 8 * PAGE_SIZE);
    let first = allocate(&oversized, &live_pages, PAGE_SIZE + REGION_ALIGNMENT);
    assert_eq!(live_pages.load(Ordering::Relaxed), 1);
    drop(first);
    let reused_oversized = allocate(&oversized, &live_pages, PAGE_SIZE + REGION_ALIGNMENT);
    assert_eq!(live_pages.load(Ordering::Relaxed), 1);
    drop(reused_oversized);

    let big = allocate(&oversized, &live_pages, 2 * PAGE_SIZE);
    assert_eq!(live_pages.load(Ordering::Relaxed), 2);
    drop(big);

    let tiny = allocate(&oversized, &live_pages, 64);
    assert_eq!(tiny.page().size, PAGE_SIZE);
    assert_eq!(live_pages.load(Ordering::Relaxed), 3);
}

#[uzu_test]
fn empty_pages_respect_lru_budget_and_oversized_bypass() {
    let live_pages = Arc::new(AtomicUsize::new(0));
    let allocator = BlockAllocator::new(PAGE_SIZE, 3 * PAGE_SIZE);

    let a = allocate(&allocator, &live_pages, PAGE_SIZE);
    let b = allocate(&allocator, &live_pages, PAGE_SIZE);
    let c = allocate(&allocator, &live_pages, 2 * PAGE_SIZE);
    drop(c);
    drop(a);
    assert_eq!(live_pages.load(Ordering::Relaxed), 3);
    assert_eq!(allocator.tlsf.lock().cached_empty_bytes, 3 * PAGE_SIZE);

    let c2 = allocate(&allocator, &live_pages, 2 * PAGE_SIZE);
    drop(c2);
    assert_eq!(live_pages.load(Ordering::Relaxed), 3);
    assert_eq!(allocator.tlsf.lock().cached_empty_bytes, 3 * PAGE_SIZE);

    let oversized = allocate(&allocator, &live_pages, 4 * PAGE_SIZE);
    assert_eq!(live_pages.load(Ordering::Relaxed), 4);
    drop(oversized);
    assert_eq!(live_pages.load(Ordering::Relaxed), 3);
    assert_eq!(allocator.tlsf.lock().cached_empty_bytes, 3 * PAGE_SIZE);

    drop(b);
    assert_eq!(live_pages.load(Ordering::Relaxed), 2);
    assert_eq!(allocator.tlsf.lock().cached_empty_bytes, 3 * PAGE_SIZE);

    let check_2p = allocate(&allocator, &live_pages, 2 * PAGE_SIZE);
    assert_eq!(live_pages.load(Ordering::Relaxed), 2);
    assert_eq!(allocator.tlsf.lock().cached_empty_bytes, PAGE_SIZE);
    check(&allocator, &[check_2p], &live_pages);
}

#[uzu_test]
fn upstream_error_leaves_allocator_unchanged() {
    let live_pages = Arc::new(AtomicUsize::new(0));
    let allocator = BlockAllocator::new(PAGE_SIZE, PAGE_SIZE);
    assert!(matches!(allocator.allocate(PAGE_SIZE, |_| Err("oom")), Err("oom")));
    check(&allocator, &[], &live_pages);
    assert_eq!(live_pages.load(Ordering::Relaxed), 0);

    let ok = allocate(&allocator, &live_pages, PAGE_SIZE);
    assert_eq!(live_pages.load(Ordering::Relaxed), 1);
    check(&allocator, &[ok], &live_pages);
}

#[uzu_test]
fn concurrent_traces_release_every_page() {
    let live_pages = Arc::new(AtomicUsize::new(0));
    let allocator = BlockAllocator::new(PAGE_SIZE, 8 * PAGE_SIZE);
    thread::scope(|scope| {
        for thread_index in 0..4 {
            let allocator = &allocator;
            let live_pages = &live_pages;
            scope.spawn(move || {
                let mut live = Vec::new();
                for step in 0..2000 {
                    live.push(allocate(allocator, live_pages, (step * 97 + thread_index * 31) % (3 * PAGE_SIZE) + 1));
                    if step % 3 != 0 {
                        live.swap_remove(step * 7 % live.len());
                    }
                }
            });
        }
    });
    check(&allocator, &[], &live_pages);
    drop(allocator);
    assert_eq!(live_pages.load(Ordering::Relaxed), 0);
}
