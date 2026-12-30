use std::ops::Range;

use shoji::traits::backend::token_layout::TokenClass::{Answer, Reasoning, User};

use super::*;

type Change = (u32, Option<TokenClass>);
type Span = (Range<u32>, TokenClass);

fn build(pushes: &[Change]) -> TokenClassChanges {
    let mut changes = TokenClassChanges::default();
    for &(position, class) in pushes {
        changes.push(position, class);
    }
    changes
}

fn changes(pushes: &[Change]) -> Vec<Change> {
    build(pushes).changes.iter().map(|change| (change.position, change.class)).collect()
}

fn spans(
    pushes: &[Change],
    total_length: u32,
) -> Vec<Span> {
    build(pushes).spans(total_length).into_iter().map(|span| (span.range, span.class)).collect()
}

#[test]
fn push_records_a_new_class() {
    assert_eq!(changes(&[(0, Some(User)), (5, Some(Answer))]), [(0, Some(User)), (5, Some(Answer))]);
}

#[test]
fn push_skips_the_same_class() {
    assert_eq!(changes(&[(0, Some(User)), (5, Some(User))]), [(0, Some(User))]);
}

#[test]
fn push_skips_a_leading_none() {
    assert_eq!(changes(&[(0, None), (3, Some(User))]), [(3, Some(User))]);
}

#[test]
fn push_records_none_after_a_class() {
    assert_eq!(changes(&[(0, Some(User)), (5, None), (7, None)]), [(0, Some(User)), (5, None)]);
}

#[test]
fn push_replaces_a_change_at_the_same_position() {
    assert_eq!(
        changes(&[(0, Some(User)), (5, Some(Reasoning)), (5, Some(Answer))]),
        [(0, Some(User)), (5, Some(Answer))]
    );
}

#[test]
fn push_drops_a_change_that_returns_to_the_previous_class() {
    assert_eq!(changes(&[(0, Some(User)), (5, Some(Reasoning)), (5, Some(User))]), [(0, Some(User))]);
}

#[test]
fn push_of_none_at_the_only_position_empties_the_list() {
    assert_eq!(changes(&[(0, Some(User)), (0, None)]), []);
}

#[test]
fn spans_of_no_changes_are_empty() {
    assert_eq!(spans(&[], 10), []);
}

#[test]
fn spans_end_at_the_next_change_and_at_the_total_length() {
    assert_eq!(
        spans(&[(0, Some(User)), (4, Some(Reasoning)), (7, Some(Answer))], 10),
        [(0..4, User), (4..7, Reasoning), (7..10, Answer)]
    );
}

#[test]
fn spans_leave_a_gap_where_the_class_is_none() {
    assert_eq!(spans(&[(2, Some(User)), (5, None), (7, Some(Answer))], 10), [(2..5, User), (7..10, Answer)]);
}

#[test]
fn spans_end_with_a_gap_after_a_trailing_none() {
    assert_eq!(spans(&[(0, Some(User)), (5, None)], 10), [(0..5, User)]);
}

#[test]
fn spans_skip_a_change_at_the_total_length() {
    assert_eq!(spans(&[(0, Some(User)), (10, Some(Answer))], 10), [(0..10, User)]);
}

#[test]
fn spans_are_cut_at_a_total_length_inside_a_span() {
    assert_eq!(
        spans(&[(0, Some(User)), (4, Some(Reasoning)), (7, Some(Answer))], 5),
        [(0..4, User), (4..5, Reasoning)]
    );
}

#[test]
fn spans_are_cut_at_a_total_length_inside_a_gap() {
    assert_eq!(spans(&[(0, Some(User)), (4, None), (7, Some(Answer))], 5), [(0..4, User)]);
}

#[test]
fn spans_of_zero_total_length_are_empty() {
    assert_eq!(spans(&[(0, Some(User))], 0), []);
}
