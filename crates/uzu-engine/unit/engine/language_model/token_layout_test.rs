#![allow(clippy::single_range_in_vec_init)]

use std::{ops::Range, sync::Arc};

use futures::executor::block_on;
use shoji::{
    traits::backend::token_layout::{TokenClass, TokenLayout, TokenSpan},
    types::session::vision::{VisionImage, VisionPixelLayout},
};
use uzu_engine_macros::uzu_test;

use super::token_layout_in_rows;
use crate::{
    engine::{
        Engine,
        language_model::stream::{LanguageModelInput, LanguageModelStreamError},
    },
    tests::{helpers::for_each_non_cpu_backend, path::get_test_model_path},
};

fn layout(
    length: usize,
    spans: &[Range<u32>],
) -> TokenLayout {
    TokenLayout {
        length,
        spans: spans
            .iter()
            .map(|range| TokenSpan {
                range: range.clone(),
                class: TokenClass::User,
            })
            .collect(),
    }
}

fn ranges(layout: &TokenLayout) -> Vec<Range<u32>> {
    layout.spans.iter().map(|span| span.range.clone()).collect()
}

fn rows(
    length: usize,
    spans: &[Range<u32>],
    images: &[Range<u32>],
) -> (usize, Vec<Range<u32>>) {
    let layout = token_layout_in_rows(&layout(length, spans), images).unwrap();
    (layout.length, ranges(&layout))
}

fn gray_image(
    width: u32,
    height: u32,
) -> VisionImage {
    VisionImage {
        pixels: vec![128; (width * height * 3) as usize].into(),
        layout: VisionPixelLayout::RGB,
        width,
        height,
    }
}

#[uzu_test]
fn rows_without_images_are_tokens() {
    assert_eq!(rows(9, &[0..3, 4..9], &[]), (9, vec![0..3, 4..9]));
}

#[uzu_test]
fn image_stretches_its_span_and_moves_the_next_ones() {
    assert_eq!(rows(100, &[0..20, 20..60, 65..100], &[10..1010]), (1099, vec![0..1019, 1019..1059, 1064..1099]));
}

#[uzu_test]
fn shifts_of_images_add_up() {
    // Tokens 2, 4 and 5 are images of 4, 1 and 3 rows.
    assert_eq!(rows(10, &[0..3, 3..6, 6..10], &[2..6, 7..8, 8..11]), (15, vec![0..6, 6..11, 11..15]));
}

#[uzu_test]
fn image_on_a_border_belongs_to_the_span_that_it_starts() {
    assert_eq!(rows(6, &[0..2, 2..6], &[2..12]), (15, vec![0..2, 2..15]));
    assert_eq!(rows(6, &[0..6], &[0..10]), (15, vec![0..15]));
}

#[uzu_test]
fn image_without_a_class_moves_only_what_follows() {
    assert_eq!(rows(6, &[0..2, 3..5], &[2..12]), (15, vec![0..2, 12..14]));
    assert_eq!(rows(6, &[0..2], &[3..13]), (15, vec![0..2]));
}

#[uzu_test]
#[allow(clippy::reversed_empty_ranges)]
fn invalid_spans_are_rejected() {
    for spans in [[2..3, 0..1], [0..3, 2..4], [0..2, 4..3], [0..2, 3..7]] {
        assert!(token_layout_in_rows(&layout(6, &spans), &[1..5]).is_none(), "{spans:?}");
    }
    for length in [6, usize::MAX] {
        assert!(token_layout_in_rows(&layout(length, &[0..u32::MAX]), &[1..5]).is_none(), "{length}");
    }
}

/// `TEST_MODEL` is a registry id or a directory of a model with a vision encoder.
#[uzu_test]
#[ignore]
fn prefill_counts_the_rows_of_new_and_cached_images() {
    let model_path = get_test_model_path();
    for_each_non_cpu_backend!(|B| {
        let engine = block_on(Engine::<B>::new()).unwrap();
        let runtime = tokio::runtime::Runtime::new().unwrap();
        let model = runtime.block_on(engine.load_language_model(&model_path)).unwrap();
        let vision = model.vision_model.as_ref().expect("the model has no vision encoder");
        let images = [gray_image(320, 320), gray_image(640, 256)];
        let [first, second] = images.each_ref().map(|image| vision.image_token_count(image).unwrap() as u32);
        assert!(first > 1 && second > 1 && first != second);

        let mut state = model.create_empty_state(None, 0).unwrap();
        for (image, tokens, spans, expected) in [
            (&images[0], 6, vec![0..2, 2..3, 3..6], vec![0..2, 2..2 + first, 2 + first..5 + first]),
            (
                &images[1],
                12,
                vec![0..3, 3..8, 8..9, 9..12],
                vec![
                    0..2 + first,
                    2 + first..7 + first,
                    7 + first..7 + first + second,
                    7 + first + second..10 + first + second,
                ],
            ),
        ] {
            let input = [
                LanguageModelInput::Tokens(&[1, 2]),
                LanguageModelInput::Image {
                    image,
                    pad_token_id: 0,
                },
                LanguageModelInput::Tokens(&[3, 4, 5]),
            ];

            let rows_before = state.image_kv_cache_rows.clone();
            let mut options = model.default_stream_options();
            options.token_layout = Some(Arc::new(layout(tokens + 1, &spans)));
            let error = model.stream(&input, &mut state, options).err();
            assert!(matches!(error, Some(LanguageModelStreamError::TokenLayoutMismatch { .. })), "{error:?}");
            assert_eq!(state.image_kv_cache_rows, rows_before);

            let mut options = model.default_stream_options();
            options.token_layout = Some(Arc::new(layout(tokens, &spans)));
            block_on(model.stream(&input, &mut state, options).unwrap().close()).unwrap();
            assert_eq!(ranges(state.token_layout().unwrap()), expected);
        }
        assert_eq!(state.image_kv_cache_rows, [2..2 + first, 7 + first..7 + first + second]);
    });
}
