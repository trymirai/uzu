use std::ops::Range;

use shoji::traits::backend::token_layout::{TokenLayout, TokenSpan};

/// Moves positions of tokens to rows of the KV cache.
/// An image is one token, but takes all the rows of its range in `image_kv_cache_rows`.
/// Returns `None` if the spans are out of order, overlap or go past the end of the layout.
pub fn token_layout_in_rows(
    layout: &TokenLayout,
    image_kv_cache_rows: &[Range<u32>],
) -> Option<TokenLayout> {
    let mut spans = Vec::with_capacity(layout.spans.len());
    let mut images = image_kv_cache_rows.iter().peekable();
    let mut shift = 0;
    let mut last_position = 0;
    for span in &layout.spans {
        let mut range = span.range.clone();
        for position in [&mut range.start, &mut range.end] {
            if *position < last_position || *position as usize > layout.length {
                return None;
            }
            last_position = *position;
            while let Some(image) = images.peek() {
                if image.start - shift >= *position {
                    break;
                }
                shift += image.len() as u32 - 1;
                images.next();
            }
            *position = position.checked_add(shift)?;
        }
        spans.push(TokenSpan {
            range,
            class: span.class,
        });
    }
    for image in images {
        shift += image.len() as u32 - 1;
    }

    Some(TokenLayout {
        length: layout.length.checked_add(shift as usize)?,
        spans,
    })
}

#[cfg(all(test, not(target_arch = "wasm32")))]
#[path = "../../../unit/engine/language_model/token_layout_test.rs"]
mod tests;
