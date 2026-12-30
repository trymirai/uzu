use std::ops::Range;

use shoji::traits::backend::token_layout::TokenClass::{self, Answer, Reasoning, System, ToolCall, ToolResult, User};

use super::*;
use crate::chat::hanashi::{
    config::{HanashiConfig, HanashiResolvedConfig},
    layout::token_class_rules::DefaultTokenClassRules,
};

type Spans = Vec<(Range<u32>, TokenClass)>;

const SPLIT_MARKERS: &[&str] = &["<think>", "</think>", "<tool_call>", "</tool_call>"];

const BOS: &str = "<|endoftext|>";

const DIALOGUE: &[&str] = &[
    BOS,
    "<|im_start|>",
    "system",
    "\n",
    "Be",
    "<|im_end|>",
    "\n",
    "<|im_start|>",
    "user",
    "\n",
    "Hi",
    "<|im_end|>",
    "\n",
    "<|im_start|>",
    "assistant",
    "\n",
    "<think>",
    "Hm",
    "</think>",
    "<tool_call>",
    "{}",
    "</tool_call>",
    "<|im_end|>",
    "\n",
    "<|im_start|>",
    "user",
    "\n",
    "<tool_response>",
    "1",
    "</tool_response>",
    "<|im_end|>",
    "\n",
    "<|im_start|>",
    "assistant",
    "\n",
    "Ok",
];

fn config() -> HanashiResolvedConfig {
    HanashiConfig::Qwen35.resolve().unwrap()
}

fn tracker(config: &HanashiResolvedConfig) -> TokenLayoutTracker {
    TokenLayoutTracker::new(
        config.parsing.reduction.clone(),
        config.parsing.framing_config().tokens.into_iter().collect(),
        SPLIT_MARKERS.iter().map(|marker| marker.to_string()).collect(),
        Box::new(DefaultTokenClassRules),
    )
    .unwrap()
}

fn tokens(fragments: &[&str]) -> Vec<Token> {
    fragments
        .iter()
        .map(|fragment| Token {
            id: 7,
            value: fragment.to_string(),
            is_special: *fragment == BOS || fragment.starts_with("<|im_"),
        })
        .collect()
}

fn spans(tracker: &TokenLayoutTracker) -> Spans {
    tracker.layout().spans.into_iter().map(|span| (span.range, span.class)).collect()
}

fn spans_of(fragments: &[&str]) -> Spans {
    let config = config();
    let mut tracker = tracker(&config);
    tracker.update(&tokens(fragments), &config.rendering).unwrap();
    assert_eq!(tracker.layout().length, fragments.len());
    spans(&tracker)
}

#[test]
fn dialogue_gets_the_classes_of_its_parts() {
    assert_eq!(
        spans_of(DIALOGUE),
        [
            (1..7, System),
            (7..13, User),
            (13..16, Answer),
            (16..19, Reasoning),
            (19..22, ToolCall),
            (22..24, Answer),
            (24..32, ToolResult),
            (32..36, Answer),
        ]
    );
}

#[test]
fn no_tokens_give_an_empty_layout() {
    let config = config();
    let mut tracker = tracker(&config);
    assert_eq!(tracker.layout().length, 0);
    tracker.update(&[], &config.rendering).unwrap();
    assert_eq!(tracker.layout().length, 0);
    assert_eq!(spans(&tracker), []);
}

#[test]
fn special_tokens_only_give_no_spans() {
    assert_eq!(spans_of(&[BOS, BOS]), []);
}

#[test]
fn special_token_that_is_no_marker_keeps_the_class_before_it() {
    assert_eq!(spans_of(&["<|im_start|>", "user", "\n", "Hi", BOS, "<|im_end|>", BOS]), [(0..7, User)]);
}

#[test]
fn update_token_by_token_equals_one_update() {
    let config = config();
    let tokens = tokens(DIALOGUE);
    let mut tracker = tracker(&config);
    for length in 1..=tokens.len() {
        tracker.update(&tokens[..length], &config.rendering).unwrap();
        assert_eq!(tracker.layout().length, length);
        assert_eq!(spans(&tracker), spans_of(&DIALOGUE[..length]), "{length}");
    }
}

#[test]
fn update_in_chunks_equals_one_update() {
    let config = config();
    let tokens = tokens(DIALOGUE);
    for chunk in 2..tokens.len() {
        let mut tracker = tracker(&config);
        for length in (chunk..tokens.len()).step_by(chunk).chain([tokens.len()]) {
            tracker.update(&tokens[..length], &config.rendering).unwrap();
        }
        assert_eq!(spans(&tracker), spans_of(DIALOGUE), "{chunk}");
    }
}

#[test]
fn update_without_new_tokens_changes_nothing() {
    let config = config();
    let tokens = tokens(DIALOGUE);
    let mut tracker = tracker(&config);
    tracker.update(&tokens, &config.rendering).unwrap();
    tracker.update(&tokens, &config.rendering).unwrap();
    assert_eq!(tracker.layout().length, tokens.len());
    assert_eq!(spans(&tracker), spans_of(DIALOGUE));
}

#[test]
fn open_message_changes_its_class_as_it_grows() {
    let config = config();
    let tokens = tokens(&["<|im_start|>", "user", "\n", "<tool_response>", "1", "</tool_response>", "Thanks"]);
    let mut tracker = tracker(&config);
    tracker.update(&tokens[..6], &config.rendering).unwrap();
    assert_eq!(spans(&tracker), [(0..6, ToolResult)]);
    tracker.update(&tokens, &config.rendering).unwrap();
    assert_eq!(spans(&tracker), [(0..3, User), (3..6, ToolResult), (6..7, User)]);
}

#[test]
fn shorter_token_list_starts_over() {
    let config = config();
    let mut tracker = tracker(&config);
    tracker.update(&tokens(DIALOGUE), &config.rendering).unwrap();
    tracker.update(&tokens(&["<|im_start|>", "user", "\n", "Hi"]), &config.rendering).unwrap();
    assert_eq!(tracker.layout().length, 4);
    assert_eq!(spans(&tracker), [(0..4, User)]);
}

#[test]
fn reset_empties_the_layout() {
    let config = config();
    let mut tracker = tracker(&config);
    tracker.update(&tokens(DIALOGUE), &config.rendering).unwrap();
    tracker.reset();
    assert_eq!(tracker.layout().length, 0);
    assert_eq!(spans(&tracker), []);
    tracker.update(&tokens(DIALOGUE), &config.rendering).unwrap();
    assert_eq!(spans(&tracker), spans_of(DIALOGUE));
}

#[test]
fn update_remembers_the_last_parsed_token() {
    let config = config();
    let mut tokens = tokens(&["<|im_start|>", "user", "\n", "Hi"]);
    tokens[3].id = 9;
    let mut tracker = tracker(&config);
    tracker.update(&tokens[..2], &config.rendering).unwrap();
    assert_eq!(tracker.last_parsed_token_id, Some(7));
    tracker.update(&tokens, &config.rendering).unwrap();
    assert_eq!(tracker.last_parsed_token_id, Some(9));
    tracker.reset();
    assert_eq!(tracker.last_parsed_token_id, None);
}

#[test]
fn token_list_of_the_same_length_with_another_last_token_starts_over() {
    let config = config();
    let mut tracker = tracker(&config);
    tracker.update(&tokens(&["<|im_start|>", "user", "\n", "Hi"]), &config.rendering).unwrap();
    let mut other = tokens(&["<|im_start|>", "assistant", "\n", "Hi"]);
    other[3].id = 9;
    tracker.update(&other, &config.rendering).unwrap();
    assert_eq!(spans(&tracker), [(0..4, Answer)]);
}

#[test]
fn longer_token_list_with_another_token_at_the_cursor_starts_over() {
    let config = config();
    let mut tracker = tracker(&config);
    tracker.update(&tokens(&["<|im_start|>", "user"]), &config.rendering).unwrap();
    let mut other = tokens(&["<|im_start|>", "assistant", "\n", "Hi"]);
    other[1].id = 9;
    tracker.update(&other, &config.rendering).unwrap();
    assert_eq!(spans(&tracker), [(0..4, Answer)]);
}

const REPLY_START: &[&str] = &["<|im_start|>", "assistant", "\n"];

fn reply(fragments: &[&str]) -> Vec<Token> {
    tokens(&[REPLY_START, fragments].concat())
}

#[test]
fn marker_in_pieces_is_a_marker() {
    assert_eq!(
        spans_of(&[REPLY_START, &["Hi", "<", "tool", "_call", ">", "{}", "</", "tool_call>", "Ok"]].concat()),
        [(0..4, Answer), (4..11, ToolCall), (11..12, Answer)]
    );
}

#[test]
fn marker_in_pieces_equals_the_whole_marker() {
    assert_eq!(
        spans_of(&[REPLY_START, &["<", "think", ">", "Hm", "</think", ">", "Hi"]].concat()),
        [(0..3, Answer), (3..9, Reasoning), (9..10, Answer)]
    );
    assert_eq!(
        spans_of(&[REPLY_START, &["<think>", "Hm", "</think>", "Hi"]].concat()),
        [(0..3, Answer), (3..6, Reasoning), (6..7, Answer)]
    );
}

#[test]
fn unfinished_marker_at_the_end_waits_for_its_last_piece() {
    let config = config();
    let tokens = reply(&["Hi", "<", "tool", "_call", ">", "{}"]);
    let mut tracker = tracker(&config);
    for length in 5..=7 {
        tracker.update(&tokens[..length], &config.rendering).unwrap();
        assert_eq!(tracker.layout().length, length);
        assert_eq!(spans(&tracker), [(0..length as u32, Answer)]);
    }
    tracker.update(&tokens[..8], &config.rendering).unwrap();
    assert_eq!(spans(&tracker), [(0..4, Answer), (4..8, ToolCall)]);
    tracker.update(&tokens, &config.rendering).unwrap();
    assert_eq!(spans(&tracker), [(0..4, Answer), (4..9, ToolCall)]);
}

#[test]
fn pieces_that_do_not_finish_a_marker_are_text() {
    assert_eq!(spans_of(&[REPLY_START, &["<", "tool", "box", ">", "Hi"]].concat()), [(0..8, Answer)]);
    assert_eq!(spans_of(&[REPLY_START, &["<", "<", "think", ">", "Hi"]].concat()), [(0..4, Answer), (4..8, Reasoning)]);
}

#[test]
fn special_or_empty_token_between_pieces_breaks_the_marker() {
    assert_eq!(spans_of(&[REPLY_START, &["<", BOS, "think", ">", "Hi"]].concat()), [(0..8, Answer)]);
    assert_eq!(spans_of(&[REPLY_START, &["<", "", "think", ">", "Hi"]].concat()), [(0..8, Answer)]);
}

#[test]
fn whole_marker_after_pieces_is_still_a_marker() {
    assert_eq!(spans_of(&[REPLY_START, &["<", "<think>", "Hm"]].concat()), [(0..4, Answer), (4..6, Reasoning)]);
}

#[test]
fn special_marker_in_pieces_is_text() {
    assert_eq!(
        spans_of(&[REPLY_START, &["Hi", "<|im_", "end|>", "<|im_", "start|>", "user", "\n", "Hi"]].concat()),
        [(0..11, Answer)]
    );
}

#[test]
fn pieces_token_by_token_equal_one_update() {
    let config = config();
    let fragments = [
        REPLY_START,
        &["<", "think", ">", "Hm", "<", "/think", ">", "<", "x", "<tool", "_call>", "{}", "</tool_call", ">"],
        &["<|im_end|>", "\n", "<|im_start|>", "user", "\n", "<", "Hi"],
    ]
    .concat();
    let tokens = tokens(&fragments);
    let mut tracker = tracker(&config);
    for length in 1..=tokens.len() {
        tracker.update(&tokens[..length], &config.rendering).unwrap();
        assert_eq!(tracker.layout().length, length);
    }
    assert_eq!(spans(&tracker), spans_of(&fragments));
    assert_eq!(
        spans(&tracker),
        [(0..3, Answer), (3..10, Reasoning), (10..12, Answer), (12..17, ToolCall), (17..19, Answer), (19..24, User)]
    );
}

#[test]
fn replaced_tokens_behind_unfinished_pieces_start_over() {
    let config = config();
    let mut tracker = tracker(&config);
    tracker.update(&reply(&["Hi", "<", "tool"]), &config.rendering).unwrap();
    let mut other = tokens(&["<|im_start|>", "user", "\n", "Hi", "<", "tool"]);
    other[3].id = 9;
    tracker.update(&other, &config.rendering).unwrap();
    assert_eq!(spans(&tracker), [(0..6, User)]);
}

#[test]
fn token_list_cut_before_unfinished_pieces_gets_shorter() {
    let config = config();
    let tokens = reply(&["Hi", "<", "tool"]);
    let mut tracker = tracker(&config);
    tracker.update(&tokens, &config.rendering).unwrap();
    assert_eq!(tracker.layout().length, 6);
    tracker.update(&tokens[..4], &config.rendering).unwrap();
    assert_eq!(tracker.layout().length, 4);
    assert_eq!(spans(&tracker), [(0..4, Answer)]);
}
