use uzu_engine_macros::uzu_test;

use super::{revidx, unit_interval};
use crate::tests::formal::formal_vectors;

/// Monotonic in `word`, so the extremes are the only values that could leave (0, 1),
/// where the gumbel -ln(-ln u) is +inf (wins every argmax) or -inf (loses every one).
#[uzu_test]
fn unit_interval_stays_open() {
    assert_eq!(unit_interval(u32::MAX), 1.0 - f32::powi(2.0, -24));
    assert_eq!(unit_interval(0), f32::powi(2.0, -24));
    assert_eq!(unit_interval(u8::MAX as u32), f32::powi(2.0, -24));
}

#[uzu_test]
fn revidx_matches_formal_model() {
    for vector in formal_vectors("revidx") {
        let (logit_idx, vocab_size) = (vector[0][0] as u32, vector[0][1] as u32);
        let (offset, word) = revidx(logit_idx, vocab_size);
        assert_eq!([offset, word].map(u64::from), vector[1][..], "logit_idx={logit_idx} vocab_size={vocab_size}");
    }
}
