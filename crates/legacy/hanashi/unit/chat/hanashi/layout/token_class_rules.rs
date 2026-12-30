use shoji::traits::backend::token_layout::TokenClass::{Answer, System, ToolResult, User};
use token_stream_parser::{Parser, token_stream::TokenStreamParser, types::Token};

use super::*;
use crate::chat::hanashi::config::HanashiConfig;

fn message_class(
    config: HanashiConfig,
    fragments: &[&str],
) -> Option<TokenClass> {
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
    let sections = &parser.reduction().state().sections;
    assert_eq!(sections.len(), 1);
    DefaultTokenClassRules.message_class(&sections[0], &config.rendering)
}

fn qwen_message_class(fragments: &[&str]) -> Option<TokenClass> {
    message_class(HanashiConfig::Qwen35, fragments)
}

#[test]
fn roles_give_their_classes() {
    for (role, class) in [("system", System), ("user", User), ("assistant", Answer), ("tool", ToolResult)] {
        assert_eq!(qwen_message_class(&["<|im_start|>", role, "\n", "Hi", "<|im_end|>"]), Some(class), "{role}");
    }
}

#[test]
fn unknown_role_has_no_class() {
    assert_eq!(qwen_message_class(&["<|im_start|>", "narrator", "\n", "Hi", "<|im_end|>"]), None);
}

#[test]
fn message_without_a_role_has_no_class() {
    assert_eq!(qwen_message_class(&["<|im_start|>"]), None);
    assert_eq!(qwen_message_class(&["<|im_start|>", "\n"]), None);
}

#[test]
fn text_between_messages_has_no_class() {
    assert_eq!(qwen_message_class(&["Hi"]), None);
}

#[test]
fn open_message_has_the_class_of_its_role() {
    assert_eq!(qwen_message_class(&["<|im_start|>", "assistant"]), Some(Answer));
    assert_eq!(qwen_message_class(&["<|im_start|>", "user", "\n", "Hi"]), Some(User));
}

#[test]
fn user_message_of_tool_results_only_is_a_tool_result() {
    assert_eq!(
        qwen_message_class(&[
            "<|im_start|>",
            "user",
            "\n",
            "<tool_response>",
            "1",
            "</tool_response>",
            "\n",
            "<tool_response>",
            "2",
            "</tool_response>",
            "<|im_end|>",
        ]),
        Some(ToolResult)
    );
}

#[test]
fn user_message_of_an_open_tool_result_is_a_tool_result() {
    assert_eq!(qwen_message_class(&["<|im_start|>", "user", "\n", "<tool_response>", "1"]), Some(ToolResult));
}

#[test]
fn user_message_with_text_beside_tool_results_is_a_user_message() {
    assert_eq!(
        qwen_message_class(&[
            "<|im_start|>",
            "user",
            "\n",
            "<tool_response>",
            "1",
            "</tool_response>",
            "Thanks",
            "<|im_end|>",
        ]),
        Some(User)
    );
}

#[test]
fn user_message_with_another_group_beside_tool_results_is_a_user_message() {
    assert_eq!(
        qwen_message_class(&[
            "<|im_start|>",
            "user",
            "\n",
            "<tool_response>",
            "1",
            "</tool_response>",
            "<think>",
            "</think>",
            "<|im_end|>",
        ]),
        Some(User)
    );
}

#[test]
fn assistant_message_of_tool_results_only_is_an_answer() {
    assert_eq!(
        qwen_message_class(&["<|im_start|>", "assistant", "\n", "<tool_response>", "1", "</tool_response>"]),
        Some(Answer)
    );
}

#[test]
fn role_is_the_first_word_of_the_header() {
    assert_eq!(
        message_class(HanashiConfig::MuseGlimmer, &["<|start|>", "user", " to=", "x", "<|message|>", "Hi"]),
        Some(User)
    );
    assert_eq!(message_class(HanashiConfig::MuseGlimmer, &["<|start|>", " ", "user", "<|message|>", "Hi"]), Some(User));
}
