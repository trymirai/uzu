//! How the integer sampling parameters become the `u32` the GPU reads. `formal/engine` proves what the sampler needs
//! about these functions.

/// The context ring stores two header words before the tokens and counts all of them in `u32`.
pub const MAX_SUFFIX_REPETITION_LENGTH: i64 = u32::MAX as i64 - 2;

/// A limit above `u32::MAX` means the same as `u32::MAX`, while `as` alone would wrap it to a small one or to zero.
pub fn narrow_top_k(value: i64) -> Option<u32> {
    if value < 1 {
        None
    } else if value > u32::MAX as i64 {
        Some(u32::MAX)
    } else {
        Some(value as u32)
    }
}

#[expect(clippy::manual_range_contains, reason = "Aeneas cannot translate `RangeInclusive::contains`")]
pub fn narrow_suffix_length(value: i64) -> Option<u32> {
    if value < 1 || value > MAX_SUFFIX_REPETITION_LENGTH {
        None
    } else {
        Some(value as u32)
    }
}
