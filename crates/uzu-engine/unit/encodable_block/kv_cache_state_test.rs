use uzu_engine_macros::uzu_test;

use super::KVCacheState;
use crate::{
    backends::cpu::Cpu,
    encodable_block::{batch_topology::BatchTopology, cell_grid::CellGrid},
    tests::formal::formal_vectors,
};

fn accept(
    state: &mut KVCacheState,
    indices: &[u32],
) -> Vec<(u32, u32)> {
    state.accept(indices, indices.len() as u32).into_iter().map(|copy| (copy.source, copy.destination)).collect()
}

fn accept_all(
    state: &mut KVCacheState,
    batch: BatchTopology<Cpu>,
) {
    state.accept(&(0..batch.size()).collect::<Box<[u32]>>(), batch.position_advance(batch.size()));
}

#[uzu_test]
fn ring_accepts_append_then_wrap() {
    let mut state = KVCacheState::new(0, Some(2));

    assert_eq!(accept(&mut state, &[1]), [(1, 0)]);
    assert_eq!(state.prefix_len(), 1);

    assert!(accept(&mut state, &[0]).is_empty());
    assert_eq!(state.prefix_len(), 2);

    assert_eq!(accept(&mut state, &[0]), [(2, 0)]);
    assert_eq!(state.ring_params().unwrap().ring_offset, 1);
    assert_eq!(state.required_prefix_len(99), 2);
}

#[uzu_test]
fn ring_accept_over_capacity_keeps_last() {
    let mut state = KVCacheState::new(0, Some(2));

    // Only the last `capacity` tokens survive; earlier copies are dead.
    assert_eq!(accept(&mut state, &[0, 1, 2]), [(2, 0)]);
    assert_eq!(state.prefix_len(), 2);
    assert_eq!(state.ring_params().unwrap().ring_offset, 1);

    // Same with a wrapped ring: destinations keep rotating.
    assert_eq!(accept(&mut state, &[0, 1, 2]), [(3, 0), (4, 1)]);
    assert_eq!(state.ring_params().unwrap().ring_offset, 0);
}

#[uzu_test]
fn rope_position_after_image() {
    // 7 text tokens, then a 5×3 image in one batch or in two: HF puts the image at 7 and the next token at 7 + 5
    for chunk_bounds in [vec![0, 15], vec![0, 6, 15]] {
        let mut state = KVCacheState::new(0, None);
        accept_all(&mut state, BatchTopology::flat(7));
        for cells in chunk_bounds.windows(2) {
            assert_eq!(state.rope_position(), 7);
            accept_all(&mut state, BatchTopology::image(CellGrid::new(5, 3, 1), cells[0]..cells[1]));
        }
        assert_eq!((state.context_length(), state.rope_position()), (22, 12));
        accept_all(&mut state, BatchTopology::flat(1));
        assert_eq!(state.rope_position(), 13);
    }
}

#[uzu_test]
fn accept_matches_formal_model() {
    for vector in formal_vectors("accept") {
        let (context_length, capacity) = (vector[0][0] as u32, vector[0][1] as u32);
        let indices: Vec<u32> = vector[1].iter().map(|&index| index as u32).collect();
        let expected: Vec<(u32, u32)> = vector[2].chunks(2).map(|copy| (copy[0] as u32, copy[1] as u32)).collect();
        let mut state = KVCacheState::new(context_length, (capacity != 0).then_some(capacity));
        assert_eq!(accept(&mut state, &indices), expected, "{vector:?}");
    }
}
