use half::bf16;
use uzu_engine_macros::kernel;

use crate::data_type::DataTypeRepr;

#[kernel(MapTokenIds)]
pub fn map_token_ids(
    ids: *const u32,
    mapping: *const u32,
    output: *mut u32,
    count: u32,
    vocab_size: u32,
) {
    for i in 0..count as usize {
        unsafe {
            let id = *ids.add(i);
            *output.add(i) = if id < vocab_size {
                *mapping.add(id as usize)
            } else {
                id
            };
        }
    }
}

#[kernel(GatherVocabularyLogits)]
#[variants(T, f32, bf16)]
pub fn gather_vocabulary_logits<T: DataTypeRepr>(
    packed: *const T,
    row_positions: *const u32,
    output: *mut T,
    vocab_size: u32,
    columns: u32,
    batch_size: u32,
) {
    for batch in 0..batch_size as usize {
        for token in 0..columns as usize {
            unsafe {
                let row = *row_positions.add(token) as usize;
                *output.add(batch * columns as usize + token) = *packed.add(batch * vocab_size as usize + row);
            }
        }
    }
}
