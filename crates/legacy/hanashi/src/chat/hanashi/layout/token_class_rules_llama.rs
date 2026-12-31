use shoji::traits::backend::token_layout::TokenClass;
use token_stream_parser::{framing::FramingParserSection, reduction::ReductionParserSection};

use crate::chat::hanashi::{
    layout::{
        GROUP_CONTENT,
        token_class_rules::{DefaultTokenClassRules, TokenClassRules, find_group},
    },
    renderer::RendererConfig,
};

const JSON_OPEN: char = '{';

pub(crate) struct LlamaTokenClassRules;

impl TokenClassRules for LlamaTokenClassRules {
    fn message_class(
        &self,
        message: &ReductionParserSection,
        config: &RendererConfig,
    ) -> Option<TokenClass> {
        let class = DefaultTokenClassRules.message_class(message, config)?;
        // A tool call without `<|python_tag|>` is JSON in the content, and so can an answer be.
        if class == TokenClass::Answer && content_starts_with_json(message) {
            return None;
        }
        Some(class)
    }
}

fn content_starts_with_json(message: &ReductionParserSection) -> bool {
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
    let first_character =
        tokens.iter().flat_map(|token| token.value.chars()).find(|character| !character.is_whitespace());
    first_character == Some(JSON_OPEN)
}

#[cfg(test)]
#[path = "../../../../unit/chat/hanashi/layout/token_class_rules_llama.rs"]
mod tests;
