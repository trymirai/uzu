use std::ops::Range;

use shoji::traits::backend::token_layout::TokenClass::{Answer, Reasoning, System, ToolCall, ToolResult, User};
use token_stream_parser::{
    Parser, framing::FramingParserOutput, reduction::ReductionParser, token_stream::TokenStreamParser,
};

use super::*;
use crate::chat::hanashi::{
    config::HanashiConfig,
    layout::{token_class_rules::DefaultTokenClassRules, token_class_rules_inkling::InklingTokenClassRules},
};

fn spans(
    config: HanashiConfig,
    fragments: &[&str],
) -> Vec<(Range<u32>, TokenClass)> {
    let config = config.resolve().unwrap();
    let mut parser = TokenStreamParser::new(config.parsing).unwrap();
    for (position, fragment) in fragments.iter().enumerate() {
        parser
            .push_bulk(&Token {
                id: position as u32,
                value: fragment.to_string(),
                is_special: false,
            })
            .unwrap();
    }

    let mut changes = TokenClassChanges::default();
    for message in &parser.reduction().state().sections {
        changes.push_message(message, &DefaultTokenClassRules, &config.rendering);
    }
    changes.spans(fragments.len() as u32).into_iter().map(|span| (span.range, span.class)).collect()
}

fn qwen_spans(fragments: &[&str]) -> Vec<(Range<u32>, TokenClass)> {
    spans(HanashiConfig::Qwen35, fragments)
}

#[test]
fn message_is_one_span_with_its_markers() {
    assert_eq!(qwen_spans(&["<|im_start|>", "user", "\n", "Hi", "<|im_end|>"]), [(0..5, User)]);
}

#[test]
fn text_between_messages_goes_with_the_message_before_it() {
    assert_eq!(
        qwen_spans(&["<|im_start|>", "system", "\n", "Be", "<|im_end|>", "\n", "<|im_start|>", "user", "\n", "Hi"]),
        [(0..6, System), (6..10, User)]
    );
}

#[test]
fn text_before_the_first_message_has_no_class() {
    assert_eq!(qwen_spans(&["\n", "<|im_start|>", "user", "\n", "Hi"]), [(1..5, User)]);
}

#[test]
fn message_of_an_unknown_role_is_a_gap() {
    assert_eq!(
        qwen_spans(&[
            "<|im_start|>",
            "user",
            "\n",
            "Hi",
            "<|im_end|>",
            "<|im_start|>",
            "narrator",
            "\n",
            "Hm",
            "<|im_end|>",
            "<|im_start|>",
            "assistant",
        ]),
        [(0..5, User), (10..12, Answer)]
    );
}

#[test]
fn reasoning_and_tool_calls_of_an_answer_have_their_classes() {
    assert_eq!(
        qwen_spans(&[
            "<|im_start|>",
            "assistant",
            "\n",
            "<think>",
            "Hm",
            "</think>",
            "Hi",
            "<tool_call>",
            "{}",
            "</tool_call>",
            "<|im_end|>",
        ]),
        [(0..3, Answer), (3..6, Reasoning), (6..7, Answer), (7..10, ToolCall), (10..11, Answer)]
    );
}

#[test]
fn reasoning_closed_by_a_tool_call_ends_there() {
    assert_eq!(
        qwen_spans(&["<|im_start|>", "assistant", "\n", "<think>", "Hm", "<tool_call>", "{}", "</tool_call>"]),
        [(0..3, Answer), (3..5, Reasoning), (5..8, ToolCall)]
    );
}

#[test]
fn open_reasoning_lasts_to_the_end() {
    assert_eq!(qwen_spans(&["<|im_start|>", "assistant", "\n", "<think>", "Hm"]), [(0..3, Answer), (3..5, Reasoning)]);
}

#[test]
fn empty_reasoning_is_its_markers() {
    assert_eq!(
        qwen_spans(&["<|im_start|>", "assistant", "\n", "<think>", "</think>", "Hi"]),
        [(0..3, Answer), (3..5, Reasoning), (5..6, Answer)]
    );
}

#[test]
fn reasoning_and_tool_call_markers_outside_an_answer_are_content() {
    assert_eq!(
        qwen_spans(&[
            "<|im_start|>",
            "system",
            "\n",
            "<tool_call>",
            "{}",
            "</tool_call>",
            "<think>",
            "</think>",
            "<|im_end|>",
        ]),
        [(0..9, System)]
    );
}

#[test]
fn tool_results_beside_the_text_of_a_user_have_their_class() {
    assert_eq!(
        qwen_spans(
            &["<|im_start|>", "user", "\n", "<tool_response>", "1", "</tool_response>", "Thanks", "<|im_end|>",]
        ),
        [(0..3, User), (3..6, ToolResult), (6..8, User)]
    );
}

#[test]
fn user_message_of_tool_results_only_is_one_span() {
    assert_eq!(
        qwen_spans(&["<|im_start|>", "user", "\n", "<tool_response>", "1", "</tool_response>", "<|im_end|>"]),
        [(0..7, ToolResult)]
    );
}

#[test]
fn tool_result_markers_in_a_message_without_a_class_have_no_class() {
    assert_eq!(qwen_spans(&["<|im_start|>", "narrator", "\n", "<tool_response>", "1", "</tool_response>"]), []);
}

#[test]
fn stray_marker_keeps_the_class_around_it() {
    assert_eq!(qwen_spans(&["<|im_start|>", "assistant", "\n", "Hi", "</think>", "there"]), [(0..6, Answer)]);
}

#[test]
fn lfm_tool_calls_have_their_class() {
    assert_eq!(
        spans(
            HanashiConfig::Lfm25Thinking,
            &["<|im_start|>", "assistant", "\n", "<|tool_call_start|>", "[]", "<|tool_call_end|>", "Ok", "<|im_end|>"]
        ),
        [(0..3, Answer), (3..6, ToolCall), (6..8, Answer)]
    );
}

fn inkling_spans(fragments: &[&str]) -> Vec<(Range<u32>, TokenClass)> {
    let config = HanashiConfig::Inkling2Mini.resolve().unwrap();
    let reduction = config.parsing.token_layout.reduction.unwrap();
    let markers = reduction.collect_framing_tokens();
    let mut parser = ReductionParser::new(reduction).unwrap();
    for (position, fragment) in fragments.iter().enumerate() {
        let token = Token {
            id: position as u32,
            value: fragment.to_string(),
            is_special: false,
        };
        let frame = if markers.contains(&token.value) {
            FramingParserOutput::Added(FramingParserSection::Marker(token))
        } else {
            FramingParserOutput::Extended(token)
        };
        parser.push(&frame).unwrap();
    }

    let mut changes = TokenClassChanges::default();
    for message in &parser.state().sections {
        changes.push_message(message, &InklingTokenClassRules, &config.rendering);
    }
    changes.spans(fragments.len() as u32).into_iter().map(|span| (span.range, span.class)).collect()
}

#[test]
fn header_goes_with_the_group_that_follows_it() {
    assert_eq!(
        inkling_spans(&["<|message_model|>", "<|content_thinking|>", "Hm", "<|end_message|>"]),
        [(0..4, Reasoning)]
    );
    assert_eq!(
        inkling_spans(&["<|message_model|>", "inspect", "<|content_invoke_tool_json|>", "{}", "<|end_message|>"]),
        [(0..5, ToolCall)]
    );
    assert_eq!(inkling_spans(&["<|message_model|>", "<|content_text|>", "A", "<|end_message|>"]), [(0..4, Answer)]);
}

#[test]
fn header_without_a_group_has_the_class_of_the_message() {
    assert_eq!(inkling_spans(&["<|message_model|>"]), [(0..1, Answer)]);
    assert_eq!(inkling_spans(&["<|message_model|>", "inspect"]), [(0..2, Answer)]);
    assert_eq!(
        inkling_spans(&["<|message_tool|>", "inspect", "<|content_text|>", "ok", "<|end_message|>"]),
        [(0..5, ToolResult)]
    );
}

#[test]
fn groups_under_one_header_are_classed_one_by_one() {
    assert_eq!(
        inkling_spans(&[
            "<|message_model|>",
            "<|content_thinking|>",
            "Hm",
            "<|end_message|>",
            "<|content_text|>",
            "A",
            "<|end_message|>",
            "\n",
            "<|content_invoke_tool_json|>",
            "{}",
            "<|end_message|>",
        ]),
        [(0..4, Reasoning), (4..8, Answer), (8..11, ToolCall)]
    );
}

#[test]
fn messages_of_a_dialogue_are_told_by_their_headers() {
    assert_eq!(
        inkling_spans(&[
            "<|message_system|>",
            "tool_declare",
            "<|content_xml|>",
            "[]",
            "<|end_message|>",
            "<|message_user|>",
            "<|content_text|>",
            "Hi",
            "<|end_message|>",
            "<|message_model|>",
            "<|content_thinking|>",
            "Hm",
            "<|end_message|>",
            "<|message_model|>",
            "<|content_text|>",
            "A",
            "<|end_message|>",
        ]),
        [(0..5, System), (5..9, User), (9..13, Reasoning), (13..17, Answer)]
    );
}

#[test]
fn message_with_a_channel_has_no_class() {
    assert_eq!(
        spans(
            HanashiConfig::GptOss,
            &[
                "<|start|>",
                "user",
                "<|message|>",
                "Hi",
                "<|end|>",
                "<|start|>",
                "assistant",
                "<|channel|>",
                "analysis",
                "<|message|>",
                "Hm",
                "<|end|>",
                "<|start|>",
                "assistant",
                "<|channel|>",
                "final",
                "<|message|>",
                "Hello",
                "<|return|>",
            ]
        ),
        [(0..5, User)]
    );
}

#[test]
fn message_is_classed_until_its_channel_comes() {
    assert_eq!(spans(HanashiConfig::GptOss, &["<|start|>", "assistant"]), [(0..2, Answer)]);
    assert_eq!(spans(HanashiConfig::GptOss, &["<|start|>", "assistant", "<|channel|>"]), []);
}

#[test]
fn channel_inside_an_answer_is_a_gap() {
    assert_eq!(
        spans(
            HanashiConfig::Gemma4,
            &["<|turn>", "model", "\n", "<|channel>", "thought", "\n", "Hm", "<channel|>", "Hello", "<turn|>",]
        ),
        [(0..3, Answer), (8..10, Answer)]
    );
}
