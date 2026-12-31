use shoji::traits::backend::token_layout::TokenClass::{Answer, ToolResult, User};
use token_stream_parser::{Parser, token_stream::TokenStreamParser, types::Token};

use super::*;
use crate::chat::hanashi::config::HanashiConfig;

fn message_class(fragments: &[&str]) -> Option<TokenClass> {
    let config = HanashiConfig::Llama32.resolve().unwrap();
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
    LlamaTokenClassRules.message_class(&sections[0], &config.rendering)
}

fn assistant_class(content: &[&str]) -> Option<TokenClass> {
    message_class(&[&["<|start_header_id|>", "assistant", "<|end_header_id|>"], content].concat())
}

#[test]
fn roles_give_their_classes() {
    assert_eq!(message_class(&["<|start_header_id|>", "user", "<|end_header_id|>", "\n\n", "Hi"]), Some(User));
    assert_eq!(message_class(&["<|start_header_id|>", "ipython", "<|end_header_id|>", "\n\n", "{}"]), Some(ToolResult));
    assert_eq!(assistant_class(&["\n\n", "Hi", "<|eot_id|>"]), Some(Answer));
}

#[test]
fn assistant_content_that_starts_with_json_has_no_class() {
    assert_eq!(assistant_class(&["\n\n", "{\"name\": \"echo\", \"parameters\": {}}", "<|eom_id|>"]), None);
    assert_eq!(assistant_class(&["\n\n", "{\"name\": \"echo\", \"parameters\": {}}", "<|eot_id|>"]), None);
    assert_eq!(assistant_class(&["\n", "\n {", "\"a\""]), None);
}

#[test]
fn assistant_content_that_does_not_start_with_json_is_an_answer() {
    assert_eq!(assistant_class(&[]), Some(Answer));
    assert_eq!(assistant_class(&["\n\n"]), Some(Answer));
    assert_eq!(assistant_class(&["\n\n", "See {this}"]), Some(Answer));
    assert_eq!(assistant_class(&["<|python_tag|>", "{\"name\": \"echo\"}", "<|eom_id|>"]), Some(Answer));
}

#[test]
fn user_content_that_starts_with_json_is_of_the_user() {
    assert_eq!(message_class(&["<|start_header_id|>", "user", "<|end_header_id|>", "\n\n", "{}"]), Some(User));
}
