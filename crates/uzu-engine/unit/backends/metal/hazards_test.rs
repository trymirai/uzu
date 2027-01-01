use std::range::Range;

use uzu_engine_macros::uzu_test;

use crate::{
    backends::{
        common::RowWrites,
        metal::hazards::{Access, Hazards},
    },
    tests::formal::formal_vectors,
};

fn range(
    start: u64,
    end: u64,
) -> Range<u64> {
    Range {
        start,
        end,
    }
}

#[uzu_test]
fn barriers_match_formal_model() {
    let mut hazards = Hazards::default();
    for (line, fields) in formal_vectors("hazard").into_iter().enumerate() {
        let [first, accesses, rows, barrier] = &*fields else {
            panic!("hazard vector {line}");
        };
        if first == &[1] {
            hazards = Hazards::default();
        }
        let accesses: Vec<_> = accesses
            .as_chunks::<3>()
            .0
            .iter()
            .map(|&[start, end, write]| Access {
                range: range(start, end),
                write: write == 1,
            })
            .collect();
        hazards.row_writes = match **rows {
            [start, end, row_bytes, stride] => RowWrites::new(range(start, end), row_bytes, stride),
            _ => None,
        };
        assert_eq!(hazards.dispatch(&accesses), barrier == &[1], "vector {line}: {accesses:?} {rows:?}");
    }
}

#[uzu_test]
fn row_writes_are_tracked_only_when_rows_are_few_and_separate() {
    assert!(RowWrites::new(range(0, 63 * 8 + 2), 2, 8).is_some());
    assert!(RowWrites::new(range(0, 64 * 8 + 2), 2, 8).is_none());
    assert!(RowWrites::new(range(0, 64), 8, 8).is_none());
}
