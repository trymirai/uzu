use shoji::{traits::backend::token_layout::TokenClass, types::session::chat::ChatRole};
use token_stream_parser::{ParserState, reduction::ReductionParserSection};

use crate::chat::hanashi::{
    layout::{GROUP_CHANNEL, GROUP_CONTENT, GROUP_ROLE, GROUP_TOOL_RESULT},
    renderer::RendererConfig,
};

pub(crate) trait TokenClassRules: Send + Sync {
    fn message_class(
        &self,
        message: &ReductionParserSection,
        config: &RendererConfig,
    ) -> Option<TokenClass>;
}

pub(crate) struct DefaultTokenClassRules;

impl TokenClassRules for DefaultTokenClassRules {
    fn message_class(
        &self,
        message: &ReductionParserSection,
        config: &RendererConfig,
    ) -> Option<TokenClass> {
        if find_group(message, GROUP_CHANNEL).is_some() {
            return None;
        }

        let header = message_header(message)?;
        let role_name = header.split_whitespace().next()?;

        match config.get_role_by_name(role_name) {
            ChatRole::Assistant {} => Some(TokenClass::Answer),
            ChatRole::Custom {
                ..
            } => None,
            ChatRole::Developer {} | ChatRole::System {} => Some(TokenClass::System),
            ChatRole::Tool {} => Some(TokenClass::ToolResult),
            ChatRole::User {} => {
                if find_group(message, GROUP_CONTENT).is_some_and(holds_only_tool_results) {
                    Some(TokenClass::ToolResult)
                } else {
                    Some(TokenClass::User)
                }
            },
        }
    }
}

pub(super) fn find_group<'a>(
    parent: &'a ReductionParserSection,
    group_name: &str,
) -> Option<&'a ReductionParserSection> {
    let ReductionParserSection::Group {
        sections,
        ..
    } = parent
    else {
        return None;
    };
    sections.iter().find(|section| matches!(section, ReductionParserSection::Group { name, .. } if name == group_name))
}

pub(super) fn message_header(message: &ReductionParserSection) -> Option<String> {
    let role_group = find_group(message, GROUP_ROLE)?;
    let header = role_group.tokens().iter().map(|token| token.value.as_str()).collect();
    Some(header)
}

fn holds_only_tool_results(content: &ReductionParserSection) -> bool {
    let ReductionParserSection::Group {
        sections,
        ..
    } = content
    else {
        return false;
    };

    let mut has_tool_results = false;
    for section in sections {
        match section {
            ReductionParserSection::Group {
                name,
                ..
            } if name == GROUP_TOOL_RESULT => has_tool_results = true,
            ReductionParserSection::Frame(_) if section.tokens().iter().all(|token| token.value.trim().is_empty()) => {
            },
            _ => return false,
        }
    }
    has_tool_results
}

#[cfg(test)]
#[path = "../../../../unit/chat/hanashi/layout/token_class_rules.rs"]
mod tests;
