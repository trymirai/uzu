use std::ops::Range;

use rstest::rstest;
use uzu_engine_macros::uzu_test;

use crate::{
    backends::common::{Backend, kernel::matmul::OpenTrellisLayout},
    tests::{
        helpers::{create_context, for_each_non_cpu_backend},
        matmul::trellis_open::{
            OpenTrellisOperands, V2_T4, V2_T6, V4_T6, V4_T6_R40, V4_T7, V4_T8, V4_T8_NO_RESTART, assert_matches_cpu,
            run_backend, run_cpu,
        },
    },
};

// Cases are ordered as (m, n, k).
const CASES: [(usize, usize, usize); 18] = [
    (1, 1, 64),
    (1, 1, 512),
    (1, 1, 2048),
    (1, 1, 320),
    (1, 85, 512),
    (1, 33, 2048),
    (1, 17, 5120),
    (1, 80, 5120),
    (7, 80, 5120),
    (8, 64, 2048),
    (17, 80, 5120),
    (512, 80, 5120),
    (16, 4096, 2048),
    (16, 128, 64),
    (32, 128, 64),
    (1, 6, 64),
    (1, 64, 17408),
    (2048, 2048, 128),
];

fn run_matmul<B: Backend>(
    context: &B::Context,
    format: OpenTrellisLayout,
    dimensions: (usize, usize, usize),
    gathered_rows: Option<Range<u32>>,
) {
    let operands = OpenTrellisOperands::new(format, dimensions, gathered_rows);
    let expected = run_cpu(&operands);
    let actual = run_backend::<B>(context, &operands);
    assert_matches_cpu(&format!("{format:?} {dimensions:?} {} vs cpu", std::any::type_name::<B>()), &expected, &actual);
}

fn run_shapes<B: Backend>(format: OpenTrellisLayout) {
    let context = create_context::<B>();
    // A projection's K is a whole number of restart blocks.
    let whole_blocks = |k: usize| k.is_multiple_of(format.restart_columns.unwrap_or(1) as usize);
    for dimensions in CASES.into_iter().filter(|&(_, _, k)| whole_blocks(k)) {
        run_matmul::<B>(&context, format, dimensions, None);
    }
    for m in 1..=8 {
        run_matmul::<B>(&context, format, (m, 37, 4160), None);
    }
    // Gathered rows are decoded per output element. K fits every restart size.
    for (m, n) in [(1, 512), (4, 512), (3, 37)] {
        run_matmul::<B>(&context, format, (m, n, 4160), Some(24..88));
    }
}

#[rstest]
#[test_attr(uzu_test)]
#[case::v4_t8(V4_T8)]
#[case::v2_t6(V2_T6)]
#[case::v2_t9(OpenTrellisLayout { transition_bits: 9, ..V2_T4 })]
#[case::v2_t4(V2_T4)]
#[case::v4_t6(V4_T6)]
#[case::v4_t7(V4_T7)]
#[case::v4_t6_r40(V4_T6_R40)]
#[case::v4_t8_no_restart(V4_T8_NO_RESTART)]
#[case::v2_t1(OpenTrellisLayout { transition_bits: 1, ..V2_T4 })]
#[case::v4_t1(OpenTrellisLayout { transition_bits: 1, ..V4_T8_NO_RESTART })]
#[case::v4_t2(OpenTrellisLayout { transition_bits: 2, ..V4_T8_NO_RESTART })]
fn open_trellis_projection_matches_cpu_reference(#[case] format: OpenTrellisLayout) {
    for_each_non_cpu_backend!(|B| run_shapes::<B>(format));
}
