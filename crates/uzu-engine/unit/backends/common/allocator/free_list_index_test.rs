use uzu_engine_macros::uzu_test;

use super::free_list_index;
use crate::tests::formal::formal_vectors;

#[uzu_test]
fn free_list_index_matches_formal_model() {
    for vector in formal_vectors("class") {
        let size = vector[0][0] as usize;
        assert_eq!(free_list_index(size), vector[1][0] as usize, "size={size}");
    }
}
