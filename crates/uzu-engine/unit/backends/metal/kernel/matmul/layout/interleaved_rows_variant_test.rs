use futures::executor::block_on;
use uzu_engine_macros::uzu_test;

use super::{INTERLEAVED_ROWS_STRIP_ROWS, PrepareInterleavedRowsMetalKernel, words_per_thread};
use crate::{
    backends::{
        common::{CommandBufferEncoding, CommandBufferExecutable, CommandBufferPending, Context},
        metal::{Metal, context::MetalContext},
    },
    tests::{
        formal::formal_vectors,
        helpers::{buffer_to_vec, create_buffer_with_data},
    },
};

#[uzu_test]
fn relayout_variant_matches_formal_model() {
    for vector in formal_vectors("variant") {
        let row_words = vector[0][0] as u32;
        assert_eq!(words_per_thread(row_words).unwrap_or(0), vector[1][0] as u32, "row_words={row_words}");
    }
}

/// The relayout overwrites the only copy of the weights, so the words are numbered to show where each one went.
#[uzu_test]
fn relayout_matches_formal_model() {
    let context = block_on(MetalContext::new()).expect("Metal context");
    for vector in formal_vectors("relayout") {
        let [row_words, strips] = vector[0][..] else {
            panic!("relayout vector without row words and strips");
        };
        let words: Vec<u32> = (0..INTERLEAVED_ROWS_STRIP_ROWS * row_words as u32 * strips as u32).collect();
        let mut weights = create_buffer_with_data::<Metal, u32>(&context, &words);
        let variant = words_per_thread(row_words as u32).expect("variant");
        let mut command_buffer = context.create_command_buffer(None, None).expect("command buffer");
        PrepareInterleavedRowsMetalKernel::new(&context, variant).expect("kernel").encode(
            &mut weights,
            row_words as u32,
            strips as u32,
            &mut command_buffer,
        );
        block_on(command_buffer.end_encoding().submit().wait_until_completed()).expect("relayout");

        let relaid = buffer_to_vec::<Metal, u32>(&context, &weights);
        let moved: Vec<u64> = vector[1].iter().map(|&index| relaid[index as usize].into()).collect();
        assert_eq!(moved, vector[2], "row_words={row_words}, strips={strips}");
    }
}
