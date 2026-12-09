use std::{
    convert::Infallible,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

use uzu_engine_macros::uzu_test;

use crate::backends::common::allocator::bump::BumpAllocator;

struct Page {
    live: Arc<AtomicUsize>,
}

impl Drop for Page {
    fn drop(&mut self) {
        self.live.fetch_sub(1, Ordering::Relaxed);
    }
}

fn allocate_page(
    created: &AtomicUsize,
    live: &Arc<AtomicUsize>,
) -> Result<Page, Infallible> {
    created.fetch_add(1, Ordering::Relaxed);
    live.fetch_add(1, Ordering::Relaxed);
    Ok(Page {
        live: live.clone(),
    })
}

#[uzu_test]
fn reset_reuses_base_page_and_drops_spill_pages() {
    let created = AtomicUsize::new(0);
    let live = Arc::new(AtomicUsize::new(0));
    let mut bump = BumpAllocator::new(256, 1);

    let a = bump.allocate(128, 1, |_| allocate_page(&created, &live)).unwrap();
    let b = bump.allocate(128, 1, |_| allocate_page(&created, &live)).unwrap();
    assert_eq!((created.load(Ordering::Relaxed), live.load(Ordering::Relaxed)), (1, 1));
    drop(a);
    drop(b);

    bump.reset();
    let c = bump.allocate(256, 1, |_| allocate_page(&created, &live)).unwrap();
    assert_eq!(c.range(), (0..256).into());
    assert_eq!((created.load(Ordering::Relaxed), live.load(Ordering::Relaxed)), (1, 1));
    drop(c);

    let d = bump.allocate(200, 1, |_| allocate_page(&created, &live)).unwrap();
    let e = bump.allocate(200, 1, |_| allocate_page(&created, &live)).unwrap();
    let f = bump.allocate(1024, 1, |_| allocate_page(&created, &live)).unwrap();
    assert_eq!((created.load(Ordering::Relaxed), live.load(Ordering::Relaxed)), (4, 4));
    drop(d);
    drop(e);
    drop(f);

    bump.reset();
    assert_eq!(live.load(Ordering::Relaxed), 1);
    let g = bump.allocate(256, 1, |_| allocate_page(&created, &live)).unwrap();
    assert_eq!(g.range(), (0..256).into());
    assert_eq!((created.load(Ordering::Relaxed), live.load(Ordering::Relaxed)), (4, 1));
    drop(g);

    let created = AtomicUsize::new(0);
    let live = Arc::new(AtomicUsize::new(0));
    let mut bump = BumpAllocator::new(256, 1);
    let big = bump.allocate(1024, 1, |_| allocate_page(&created, &live)).unwrap();
    let small = bump.allocate(64, 1, |_| allocate_page(&created, &live)).unwrap();
    assert_eq!((created.load(Ordering::Relaxed), live.load(Ordering::Relaxed)), (2, 2));
    drop(big);
    drop(small);

    bump.reset();
    assert_eq!(live.load(Ordering::Relaxed), 1);
    let reused = bump.allocate(256, 1, |_| allocate_page(&created, &live)).unwrap();
    assert_eq!(reused.range(), (0..256).into());
    assert_eq!((created.load(Ordering::Relaxed), live.load(Ordering::Relaxed)), (2, 1));
    drop(reused);

    let created = AtomicUsize::new(0);
    let live = Arc::new(AtomicUsize::new(0));
    let mut bump = BumpAllocator::new(256, 1);
    let big = bump.allocate(1024, 1, |_| allocate_page(&created, &live)).unwrap();
    drop(big);
    bump.reset();
    assert_eq!(live.load(Ordering::Relaxed), 0);
}
