//! Sets of integers as sorted, disjoint and coalesced ranges.

use std::range::Range;

pub fn count(ranges: &[Range<u32>]) -> u32 {
    ranges.iter().map(|range| range.end - range.start).sum()
}

/// Sorts and merges ranges that overlap or touch.
pub fn coalesce(mut ranges: Vec<Range<u32>>) -> Vec<Range<u32>> {
    ranges.retain(|range| range.start < range.end);
    ranges.sort_by_key(|range| range.start);
    let mut merged: Vec<Range<u32>> = Vec::with_capacity(ranges.len());
    for range in ranges {
        match merged.last_mut() {
            Some(last) if range.start <= last.end => last.end = last.end.max(range.end),
            _ => merged.push(range),
        }
    }
    merged
}

pub fn union(
    a: &[Range<u32>],
    b: &[Range<u32>],
) -> Vec<Range<u32>> {
    coalesce(a.iter().chain(b).copied().collect())
}

pub fn subtract(
    from: &[Range<u32>],
    removed: &[Range<u32>],
) -> Vec<Range<u32>> {
    let mut rest = Vec::new();
    for &range in from {
        let mut start = range.start;
        for hole in removed.iter().filter(|hole| hole.start < range.end && hole.end > range.start) {
            if start < hole.start {
                rest.push((start..hole.start).into());
            }
            start = start.max(hole.end);
        }
        if start < range.end {
            rest.push((start..range.end).into());
        }
    }
    rest
}

/// The multiples of `unit` that lie whole inside the ranges.
pub fn align_inward(
    ranges: &[Range<u32>],
    unit: u32,
) -> Vec<Range<u32>> {
    ranges
        .iter()
        .map(|range| (range.start.next_multiple_of(unit)..range.end / unit * unit).into())
        .filter(|range: &Range<u32>| range.start < range.end)
        .collect()
}

pub fn gcd(
    a: usize,
    b: usize,
) -> usize {
    if b == 0 {
        a
    } else {
        gcd(b, a % b)
    }
}
