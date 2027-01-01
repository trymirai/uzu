use uzu_engine_macros::uzu_test;

use super::plan_ngram_prefill_chunks;
use crate::tests::formal::formal_vectors;

#[uzu_test]
fn prefill_plan_matches_formal_model() {
    for vector in formal_vectors("plan") {
        let [total, max_batch] = vector[0][..] else {
            panic!("malformed vector {vector:?}");
        };
        let plan = plan_ngram_prefill_chunks(total as usize, max_batch as usize);
        let expected: Vec<usize> = vector[1].iter().map(|&chunk| chunk as usize).collect();
        assert_eq!(plan, expected, "total={total} max_batch={max_batch}");
    }
}
