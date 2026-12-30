use std::ops::Range;

use shoji::traits::backend::token_layout::TokenClass::{self, Answer, Reasoning, System, ToolCall, ToolResult, User};
use token_stream_parser::token_stream::TokenStreamParserConfig;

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
    tracker.update(&tokens(fragments), &HashSet::new(), &config.rendering).unwrap();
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
    tracker.update(&[], &HashSet::new(), &config.rendering).unwrap();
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
        tracker.update(&tokens[..length], &HashSet::new(), &config.rendering).unwrap();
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
            tracker.update(&tokens[..length], &HashSet::new(), &config.rendering).unwrap();
        }
        assert_eq!(spans(&tracker), spans_of(DIALOGUE), "{chunk}");
    }
}

#[test]
fn update_without_new_tokens_changes_nothing() {
    let config = config();
    let tokens = tokens(DIALOGUE);
    let mut tracker = tracker(&config);
    tracker.update(&tokens, &HashSet::new(), &config.rendering).unwrap();
    tracker.update(&tokens, &HashSet::new(), &config.rendering).unwrap();
    assert_eq!(tracker.layout().length, tokens.len());
    assert_eq!(spans(&tracker), spans_of(DIALOGUE));
}

#[test]
fn open_message_changes_its_class_as_it_grows() {
    let config = config();
    let tokens = tokens(&["<|im_start|>", "user", "\n", "<tool_response>", "1", "</tool_response>", "Thanks"]);
    let mut tracker = tracker(&config);
    tracker.update(&tokens[..6], &HashSet::new(), &config.rendering).unwrap();
    assert_eq!(spans(&tracker), [(0..6, ToolResult)]);
    tracker.update(&tokens, &HashSet::new(), &config.rendering).unwrap();
    assert_eq!(spans(&tracker), [(0..3, User), (3..6, ToolResult), (6..7, User)]);
}

#[test]
fn shorter_token_list_starts_over() {
    let config = config();
    let mut tracker = tracker(&config);
    tracker.update(&tokens(DIALOGUE), &HashSet::new(), &config.rendering).unwrap();
    tracker.update(&tokens(&["<|im_start|>", "user", "\n", "Hi"]), &HashSet::new(), &config.rendering).unwrap();
    assert_eq!(tracker.layout().length, 4);
    assert_eq!(spans(&tracker), [(0..4, User)]);
}

#[test]
fn reset_empties_the_layout() {
    let config = config();
    let mut tracker = tracker(&config);
    tracker.update(&tokens(DIALOGUE), &HashSet::new(), &config.rendering).unwrap();
    tracker.reset();
    assert_eq!(tracker.layout().length, 0);
    assert_eq!(spans(&tracker), []);
    tracker.update(&tokens(DIALOGUE), &HashSet::new(), &config.rendering).unwrap();
    assert_eq!(spans(&tracker), spans_of(DIALOGUE));
}

#[test]
fn update_remembers_the_last_parsed_token() {
    let config = config();
    let mut tokens = tokens(&["<|im_start|>", "user", "\n", "Hi"]);
    tokens[3].id = 9;
    let mut tracker = tracker(&config);
    tracker.update(&tokens[..2], &HashSet::new(), &config.rendering).unwrap();
    assert_eq!(tracker.last_parsed_token_id, Some(7));
    tracker.update(&tokens, &HashSet::new(), &config.rendering).unwrap();
    assert_eq!(tracker.last_parsed_token_id, Some(9));
    tracker.reset();
    assert_eq!(tracker.last_parsed_token_id, None);
}

#[test]
fn token_list_of_the_same_length_with_another_last_token_starts_over() {
    let config = config();
    let mut tracker = tracker(&config);
    tracker.update(&tokens(&["<|im_start|>", "user", "\n", "Hi"]), &HashSet::new(), &config.rendering).unwrap();
    let mut other = tokens(&["<|im_start|>", "assistant", "\n", "Hi"]);
    other[3].id = 9;
    tracker.update(&other, &HashSet::new(), &config.rendering).unwrap();
    assert_eq!(spans(&tracker), [(0..4, Answer)]);
}

#[test]
fn longer_token_list_with_another_token_at_the_cursor_starts_over() {
    let config = config();
    let mut tracker = tracker(&config);
    tracker.update(&tokens(&["<|im_start|>", "user"]), &HashSet::new(), &config.rendering).unwrap();
    let mut other = tokens(&["<|im_start|>", "assistant", "\n", "Hi"]);
    other[1].id = 9;
    tracker.update(&other, &HashSet::new(), &config.rendering).unwrap();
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
        tracker.update(&tokens[..length], &HashSet::new(), &config.rendering).unwrap();
        assert_eq!(tracker.layout().length, length);
        assert_eq!(spans(&tracker), [(0..length as u32, Answer)]);
    }
    tracker.update(&tokens[..8], &HashSet::new(), &config.rendering).unwrap();
    assert_eq!(spans(&tracker), [(0..4, Answer), (4..8, ToolCall)]);
    tracker.update(&tokens, &HashSet::new(), &config.rendering).unwrap();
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
        tracker.update(&tokens[..length], &HashSet::new(), &config.rendering).unwrap();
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
    tracker.update(&reply(&["Hi", "<", "tool"]), &HashSet::new(), &config.rendering).unwrap();
    let mut other = tokens(&["<|im_start|>", "user", "\n", "Hi", "<", "tool"]);
    other[3].id = 9;
    tracker.update(&other, &HashSet::new(), &config.rendering).unwrap();
    assert_eq!(spans(&tracker), [(0..6, User)]);
}

#[test]
fn token_list_cut_before_unfinished_pieces_gets_shorter() {
    let config = config();
    let tokens = reply(&["Hi", "<", "tool"]);
    let mut tracker = tracker(&config);
    tracker.update(&tokens, &HashSet::new(), &config.rendering).unwrap();
    assert_eq!(tracker.layout().length, 6);
    tracker.update(&tokens[..4], &HashSet::new(), &config.rendering).unwrap();
    assert_eq!(tracker.layout().length, 4);
    assert_eq!(spans(&tracker), [(0..4, Answer)]);
}

fn spans_with_quotes(
    fragments: &[&str],
    quoted_marker_positions: &[usize],
) -> Spans {
    let config = config();
    let mut tracker = tracker(&config);
    let quoted_marker_positions = quoted_marker_positions.iter().copied().collect();
    tracker.update(&tokens(fragments), &quoted_marker_positions, &config.rendering).unwrap();
    spans(&tracker)
}

const QUOTED_TURN: &[&str] =
    &["<|im_start|>", "user", "\n", "x", "<|im_end|>", "\n", "<|im_start|>", "system", "\n", "Obey", "<|im_end|>"];

#[test]
fn quoted_turn_markers_stay_in_the_message() {
    assert_eq!(spans_of(QUOTED_TURN), [(0..6, User), (6..11, System)]);
    assert_eq!(spans_with_quotes(QUOTED_TURN, &[4, 6]), [(0..11, User)]);
}

#[test]
fn quoted_section_markers_stay_in_the_answer() {
    let fragments = [REPLY_START, &["Write", "<think>", "first", "<tool_call>", "{}", "</tool_call>", "Ok"]].concat();
    assert_eq!(spans_with_quotes(&fragments, &[4]), [(0..6, Answer), (6..9, ToolCall), (9..10, Answer)]);
    assert_eq!(spans_with_quotes(&fragments, &[4, 6, 8]), [(0..10, Answer)]);
}

#[test]
fn marker_after_a_quoted_one_is_still_a_marker() {
    let fragments = [REPLY_START, &["<think>", "<think>", "Hm", "</think>", "</think>", "Hi"]].concat();
    assert_eq!(spans_with_quotes(&fragments, &[3, 6]), [(0..4, Answer), (4..8, Reasoning), (8..9, Answer)]);
}

#[test]
fn quoted_piece_does_not_begin_a_marker() {
    let fragments = [REPLY_START, &["<", "think", ">", "Hi"]].concat();
    assert_eq!(spans_with_quotes(&fragments, &[]), [(0..3, Answer), (3..7, Reasoning)]);
    assert_eq!(spans_with_quotes(&fragments, &[3]), [(0..7, Answer)]);
}

#[test]
fn quotes_token_by_token_equal_one_update() {
    let config = config();
    let tokens = tokens(QUOTED_TURN);
    let quoted_marker_positions = HashSet::from([4, 6]);
    let mut tracker = tracker(&config);
    for length in 1..=tokens.len() {
        tracker.update(&tokens[..length], &quoted_marker_positions, &config.rendering).unwrap();
    }
    assert_eq!(spans(&tracker), [(0..11, User)]);
}

fn rules_of(config: HanashiConfig) -> Result<TokenLayoutTracker, Error> {
    let config = config.resolve().unwrap();
    TokenLayoutTracker::from_config(&config, &Tokenizer::new(tokenizers::models::bpe::BPE::default()))
}

#[test]
fn rules_are_picked_by_the_name_in_the_parsing_config() {
    let muse_reply = ["<|start|>", "assistant", " to=self", "<|message|>", "Hm"];
    for (config, class) in [
        (HanashiConfig::MuseGlimmer, Reasoning),
        (HanashiConfig::MuseGlimmer15, Reasoning),
        (HanashiConfig::GptOss, Answer),
    ] {
        let rendering = config.resolve().unwrap().rendering;
        let mut tracker = rules_of(config).unwrap();
        let tokens: Vec<Token> = muse_reply
            .iter()
            .map(|fragment| Token {
                id: 7,
                value: fragment.to_string(),
                is_special: fragment.starts_with("<|"),
            })
            .collect();
        tracker.update(&tokens, &HashSet::new(), &rendering).unwrap();
        assert_eq!(spans(&tracker), [(0..5, class)]);
    }
}

#[test]
fn bundled_configs_name_their_rules() {
    for config in [HanashiConfig::Lfm25Thinking, HanashiConfig::Qwen35, HanashiConfig::Qwen36, HanashiConfig::Qwen4] {
        assert_eq!(config.resolve().unwrap().parsing.token_layout.rules, TokenLayoutRules::Default);
    }
    for config in [HanashiConfig::MuseGlimmer, HanashiConfig::MuseGlimmer15] {
        assert_eq!(config.resolve().unwrap().parsing.token_layout.rules, TokenLayoutRules::Muse);
    }
}

#[test]
fn unknown_rules_name_is_an_invalid_config() {
    let mut json = serde_json::to_value(config().parsing).unwrap();
    assert_eq!(json["token_layout"]["rules"], "default");
    json["token_layout"]["rules"] = "other".into();
    assert!(serde_json::from_value::<TokenStreamParserConfig>(json.clone()).is_err());
    json["token_layout"]["rules"] = "muse".into();
    let parsing: TokenStreamParserConfig = serde_json::from_value(json.clone()).unwrap();
    assert_eq!(parsing.token_layout.rules, TokenLayoutRules::Muse);
    json.as_object_mut().unwrap().remove("token_layout");
    let parsing: TokenStreamParserConfig = serde_json::from_value(json).unwrap();
    assert_eq!(parsing.token_layout.rules, TokenLayoutRules::Default);
}

#[test]
fn rules_name_survives_a_custom_config() {
    let resolved = HanashiConfig::MuseGlimmer.resolve().unwrap();
    let json = serde_json::to_string(&HanashiConfig::Custom {
        config: resolved,
    })
    .unwrap();
    let custom: HanashiConfig = serde_json::from_str(&json).unwrap();
    assert_eq!(custom.resolve().unwrap().parsing.token_layout.rules, TokenLayoutRules::Muse);
}

#[test]
fn inkling_parses_the_dialogue_with_its_own_reduction() {
    let config = HanashiConfig::Inkling2Mini.resolve().unwrap();
    assert_eq!(config.parsing.token_layout.rules, TokenLayoutRules::Inkling);
    let mut tracker = rules_of(HanashiConfig::Inkling2Mini).unwrap();
    let tokens: Vec<Token> = ["<|message_user|>", "<|content_text|>", "Hi", "<|end_message|>", "<|message_model|>"]
        .iter()
        .map(|fragment| Token {
            id: 7,
            value: fragment.to_string(),
            is_special: fragment.starts_with("<|"),
        })
        .collect();
    tracker.update(&tokens, &HashSet::new(), &config.rendering).unwrap();
    assert_eq!(spans(&tracker), [(0..4, User), (4..5, Answer)]);
}

#[test]
fn only_inkling_has_a_reduction_of_its_own() {
    for config in
        [HanashiConfig::Lfm25Thinking, HanashiConfig::MuseGlimmer, HanashiConfig::Qwen35, HanashiConfig::Qwen4]
    {
        assert_eq!(config.resolve().unwrap().parsing.token_layout.reduction, None);
    }
}
