use uzu_engine_macros::uzu_test;

use super::words_per_thread;
use crate::tests::formal::formal_vectors;

#[uzu_test]
fn relayout_variant_matches_formal_model() {
    for vector in formal_vectors("variant") {
        let row_words = vector[0][0] as u32;
        assert_eq!(words_per_thread(row_words).unwrap_or(0), vector[1][0] as u32, "row_words={row_words}");
    }
}
