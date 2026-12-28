#![allow(clippy::single_range_in_vec_init)]

use std::range::Range;

use rand::{RngExt, SeedableRng, rngs::SmallRng};
use uzu_engine_macros::uzu_test;

use super::{KVDemotionPolicy, Planner, TokenClass, TokenSpan};
use crate::utils::ranges;

fn spans(spans: &[(TokenClass, std::ops::Range<u32>)]) -> Vec<TokenSpan> {
    spans
        .iter()
        .map(|(class, range)| TokenSpan {
            range: range.clone(),
            class: *class,
        })
        .collect()
}

fn plan(
    spans: &[TokenSpan],
    end: u32,
    demoted: &[Range<u32>],
    units: u32,
) -> Vec<std::ops::Range<u32>> {
    let planner = Planner {
        spans,
        end,
        unit: 512,
        demoted,
    };
    planner.plan(units).into_iter().map(Into::into).collect()
}

use TokenClass::*;

#[uzu_test]
fn reasoning_shrinks_to_whole_units() {
    let spans = spans(&[(User, 0..300), (Reasoning, 300..2100), (User, 2100..2200)]);
    assert_eq!(plan(&spans, 2200, &[], u32::MAX), [512..2048]);
    assert_eq!(plan(&spans, 2200, &[], 1), [512..1024]);
    assert_eq!(plan(&spans, 2047, &[], u32::MAX), [512..1536], "recent rows are protected");
    assert_eq!(plan(&spans, 2200, &[(512..2048).into()], u32::MAX), [], "planning is idempotent");
}

#[uzu_test]
fn classes_go_in_order_and_completed_turns_go_first() {
    let spans = spans(&[
        (User, 0..512),
        (Reasoning, 512..1536),
        (Answer, 1536..2048),
        (ToolResult, 2048..3072),
        (User, 3072..3584),
        (Reasoning, 3584..4608),
        (ToolResult, 4608..5120),
    ]);
    assert_eq!(plan(&spans, 5120, &[], 2), [512..1536]);
    assert_eq!(plan(&spans, 5120, &[], 3), [512..1536, 2048..2560]);
    assert_eq!(plan(&spans, 5120, &[], 5), [512..3072]);
    assert_eq!(plan(&spans, 5120, &[], 6), [512..3072, 3584..4096], "a finished step of the current turn");
    assert_eq!(plan(&spans, 5120, &[], u32::MAX), [512..3072, 3584..5120]);
}

#[uzu_test]
fn touching_classes_share_units() {
    let spans = spans(&[(User, 0..10), (Reasoning, 10..700), (Answer, 700..1100), (User, 1100..1200)]);
    assert_eq!(plan(&spans, 1200, &[], u32::MAX), [512..1024]);
}

#[uzu_test]
fn random_plans_never_touch_protected_tokens() {
    let mut rng = SmallRng::seed_from_u64(3);
    for _ in 0..500 {
        let mut layout = Vec::new();
        let mut position = 0;
        for _ in 0..rng.random_range(1..40) {
            // Gaps are tokens of no class.
            position += rng.random_range(0..3) * 7;
            let end = position + rng.random_range(1u32..3000);
            layout.push(([User, Reasoning, ToolResult, Answer][rng.random_range(0..4)], position..end));
            position = end;
        }
        let spans = spans(&layout);
        let end = rng.random_range(0..=position);
        let eligible = ranges::coalesce(
            spans.iter().filter(|span| span.class != User).map(|span| Range::from(span.range.clone())).collect(),
        );
        let mut demoted = Vec::new();
        loop {
            let units = rng.random_range(1..6);
            let planned: Vec<Range<u32>> = plan(&spans, end, &demoted, units).into_iter().map(Range::from).collect();
            assert!(ranges::count(&planned) <= units * 512);
            assert!(ranges::subtract(&planned, &eligible).is_empty(), "protected tokens");
            assert_eq!(ranges::subtract(&planned, &demoted), planned, "demoted twice");
            assert!(planned.iter().all(|range| range.start % 512 == 0 && range.end % 512 == 0 && range.end <= end));
            if planned.is_empty() {
                break;
            }
            demoted = ranges::union(&demoted, &planned);
        }
        let below_end = [(0..end).into()];
        let reachable = ranges::subtract(&eligible, &ranges::subtract(&eligible, &below_end));
        assert_eq!(demoted, ranges::align_inward(&reachable, 512), "repeated plans cover every whole unit");
    }
}

#[uzu_test]
fn policy_parses_marks() {
    let policy = |high_water_bytes, low_water_bytes, recent_tokens| {
        Some(KVDemotionPolicy {
            high_water_bytes,
            low_water_bytes,
            recent_tokens,
        })
    };
    assert_eq!(KVDemotionPolicy::parse("400"), policy(400 << 20, 300 << 20, 2048));
    assert_eq!(KVDemotionPolicy::parse("400:0:0"), policy(400 << 20, 0, 0));
    for value in ["", "x", "1:2", "4:1:1:1", "-1"] {
        assert_eq!(KVDemotionPolicy::parse(value), None, "{value}");
    }
}
