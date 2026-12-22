use uzu_engine_macros::uzu_test;

use crate::tests::cold_pool::{ColdPool, copy_count};

#[uzu_test]
fn copy_count_math() {
    assert_eq!(copy_count(512 << 20, 64 << 20), 8);
    assert_eq!(copy_count(512 << 20, 100 << 20), 6);
    assert_eq!(copy_count(512 << 20, 1 << 30), 1);
}

#[uzu_test]
fn prepare_preserves_rotation() {
    let mut allocated = 0;
    let mut pool = ColdPool::new(128 << 20, || {
        allocated += 1;
        allocated
    });

    pool.prepare();
    assert_eq!(*pool.next_mut(), 1);
    pool.prepare();
    assert_eq!(*pool.next_mut(), 2);
    assert_eq!(*pool.next_mut(), 1);
    drop(pool);
    assert_eq!(allocated, 2);
}
