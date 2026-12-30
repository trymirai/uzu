use shoji::traits::backend::token_layout::TokenClass::{Answer, Reasoning, System, ToolCall, ToolResult, User};
use token_stream_parser::{Parser, token_stream::TokenStreamParser, types::Token};

use super::*;
use crate::chat::hanashi::config::HanashiConfig;

fn message_class(fragments: &[&str]) -> Option<TokenClass> {
    let config = HanashiConfig::MuseGlimmer15.resolve().unwrap();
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
    MuseTokenClassRules.message_class(&sections[0], &config.rendering)
}

#[test]
fn roles_give_their_classes() {
    for (role, class) in [("system", System), ("developer", System), ("user", User), ("assistant", Answer)] {
        assert_eq!(message_class(&["<|start|>", role, "<|message|>", "Hi", "<|eot|>"]), Some(class), "{role}");
    }
}

#[test]
fn tool_message_with_the_name_of_its_tool_is_a_tool_result() {
    assert_eq!(message_class(&["<|start|>", "tool", " inspect", "<|message|>", "done", "<|eot|>"]), Some(ToolResult));
}

#[test]
fn unknown_role_has_no_class() {
    assert_eq!(message_class(&["<|start|>", "narrator", " to=self", "<|message|>", "Hi"]), None);
    assert_eq!(message_class(&["<|start|>"]), None);
    assert_eq!(message_class(&["Hi"]), None);
}

#[test]
fn recipient_tells_what_the_assistant_writes() {
    for (recipient, class) in [("self", Reasoning), ("user", Answer), ("commentary", Answer), ("inspect", ToolCall)] {
        let header = format!(" to={recipient}");
        assert_eq!(
            message_class(&["<|start|>", "assistant", &header, "<|message|>", "Hi", "<|eom|>"]),
            Some(class),
            "{recipient}"
        );
    }
}

#[test]
fn recipient_in_pieces_is_read_when_it_is_whole() {
    assert_eq!(message_class(&["<|start|>", "assistant", " to"]), Some(Answer));
    assert_eq!(message_class(&["<|start|>", "assistant", " to", "="]), Some(ToolCall));
    assert_eq!(message_class(&["<|start|>", "assistant", " to", "=", "se"]), Some(ToolCall));
    assert_eq!(message_class(&["<|start|>", "assistant", " to", "=", "se", "lf"]), Some(Reasoning));
    assert_eq!(
        message_class(&["<|start|>", "assistant", " to", "=", "se", "lf", "<|message|>", "Hm"]),
        Some(Reasoning)
    );
}

#[test]
fn recipient_of_another_role_is_ignored() {
    assert_eq!(message_class(&["<|start|>", "user", " to=self", "<|message|>", "Hi"]), Some(User));
    assert_eq!(message_class(&["<|start|>", "tool", " to=self", "<|message|>", "Hi"]), Some(ToolResult));
}

#[test]
fn recipient_in_the_text_is_ignored() {
    assert_eq!(message_class(&["<|start|>", "assistant", "<|message|>", "send", " to=self"]), Some(Answer));
}

#[test]
fn commentary_that_starts_with_a_tool_call_is_a_tool_call() {
    let header = ["<|start|>", "assistant", " to=commentary", "<|message|>"];
    for (content, class) in [
        (&["<atem:function_calls>", "\n"][..], ToolCall),
        (&["<atem:", "function", "_calls>", "\n"], ToolCall),
        (&["<atem:function_calls>\n<atem:invoke"], ToolCall),
        (&["<atem:", "function"], Answer),
        (&["Checking ", "<atem:function_calls>"], Answer),
        (&[" ", "<atem:function_calls>"], Answer),
        (&["<atem:", "", "function_calls>"], ToolCall),
        (&[], Answer),
    ] {
        assert_eq!(message_class(&[&header[..], content].concat()), Some(class), "{content:?}");
    }
}

#[test]
fn tool_call_markup_in_an_answer_to_the_user_is_an_answer() {
    assert_eq!(
        message_class(&["<|start|>", "assistant", " to=user", "<|message|>", "<atem:function_calls>"]),
        Some(Answer)
    );
    assert_eq!(message_class(&["<|start|>", "assistant", "<|message|>", "<atem:function_calls>"]), Some(Answer));
}
