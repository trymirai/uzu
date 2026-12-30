use shoji::traits::backend::token_layout::TokenClass;
use token_stream_parser::{framing::FramingParserSection, reduction::ReductionParserSection};

use crate::chat::hanashi::{
    layout::{
        GROUP_CONTENT,
        token_class_rules::{DefaultTokenClassRules, TokenClassRules, find_group, message_header},
    },
    renderer::RendererConfig,
};

const RECIPIENT_COMMENTARY: &str = "commentary";
const RECIPIENT_PREFIX: &str = "to=";
const RECIPIENT_SELF: &str = "self";
const RECIPIENT_USER: &str = "user";
const TOOL_CALLS_OPEN: &str = "<atem:function_calls>";

pub(crate) struct MuseTokenClassRules;

impl TokenClassRules for MuseTokenClassRules {
    fn message_class(
        &self,
        message: &ReductionParserSection,
        config: &RendererConfig,
    ) -> Option<TokenClass> {
        let class = DefaultTokenClassRules.message_class(message, config)?;
        if class != TokenClass::Answer {
            return Some(class);
        }

        let header = message_header(message)?;
        let recipient = header.split_whitespace().find_map(|word| word.strip_prefix(RECIPIENT_PREFIX));
        match recipient {
            None | Some(RECIPIENT_USER) => Some(TokenClass::Answer),
            Some(RECIPIENT_SELF) => Some(TokenClass::Reasoning),
            Some(RECIPIENT_COMMENTARY) if !content_starts_with(message, TOOL_CALLS_OPEN) => Some(TokenClass::Answer),
            Some(_) => Some(TokenClass::ToolCall),
        }
    }
}

fn content_starts_with(
    message: &ReductionParserSection,
    prefix: &str,
) -> bool {
    let Some(ReductionParserSection::Group {
        sections,
        ..
    }) = find_group(message, GROUP_CONTENT)
    else {
        return false;
    };
    let Some(ReductionParserSection::Frame(FramingParserSection::Text(tokens))) = sections.first() else {
        return false;
    };

    let mut remaining_prefix = prefix;
    for token in tokens {
        if remaining_prefix.len() <= token.value.len() {
            return token.value.starts_with(remaining_prefix);
        }
        let Some(rest) = remaining_prefix.strip_prefix(token.value.as_str()) else {
            return false;
        };
        remaining_prefix = rest;
    }
    false
}

#[cfg(test)]
#[path = "../../../../unit/chat/hanashi/layout/token_class_rules_muse.rs"]
mod tests;
