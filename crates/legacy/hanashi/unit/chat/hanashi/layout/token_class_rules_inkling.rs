use shoji::traits::backend::token_layout::TokenClass::{Answer, System, ToolResult, User};
use token_stream_parser::{framing::FramingParserSection, types::Token};

use super::*;
use crate::chat::hanashi::config::HanashiConfig;

fn message(name: &str) -> ReductionParserSection {
    ReductionParserSection::Group {
        name: name.to_string(),
        open: None,
        close: None,
        finished: false,
        sections: Vec::new(),
    }
}

fn message_class(message: &ReductionParserSection) -> Option<TokenClass> {
    let config = HanashiConfig::Inkling2Mini.resolve().unwrap();
    InklingTokenClassRules.message_class(message, &config.rendering)
}

#[test]
fn group_name_is_the_role() {
    assert_eq!(message_class(&message("assistant")), Some(Answer));
    assert_eq!(message_class(&message("system")), Some(System));
    assert_eq!(message_class(&message("tool")), Some(ToolResult));
    assert_eq!(message_class(&message("user")), Some(User));
}

#[test]
fn group_of_an_unknown_role_has_no_class() {
    assert_eq!(message_class(&message("critic")), None);
}

#[test]
fn text_between_messages_has_no_class() {
    let text = ReductionParserSection::Frame(FramingParserSection::Text(vec![Token {
        id: 0,
        value: "user".to_string(),
        is_special: false,
    }]));
    assert_eq!(message_class(&text), None);
}
