use shoji::traits::backend::token_layout::TokenClass;
use token_stream_parser::{framing::FramingParserSection, reduction::ReductionParserSection, types::Token};

use crate::chat::hanashi::{
    layout::{
        GROUP_CHANNEL, GROUP_REASONING, GROUP_TOOL_CALL, GROUP_TOOL_RESULT, token_class_change::TokenClassChanges,
        token_class_rules::TokenClassRules,
    },
    renderer::RendererConfig,
};

impl TokenClassChanges {
    pub(crate) fn push_message(
        &mut self,
        message: &ReductionParserSection,
        rules: &dyn TokenClassRules,
        config: &RendererConfig,
    ) {
        let ReductionParserSection::Group {
            open,
            close,
            sections,
            ..
        } = message
        else {
            return;
        };

        let class = rules.message_class(message, config);
        let mut header_class = sections.iter().find_map(group_name).map_or(class, |name| class_in_group(name, class));
        self.push_token(open.as_ref(), header_class);
        for section in sections {
            if group_name(section).is_some() {
                header_class = class;
            }
            self.push_section(section, header_class);
        }
        self.push_token(close.as_ref(), class);
    }

    fn push_section(
        &mut self,
        section: &ReductionParserSection,
        outer_class: Option<TokenClass>,
    ) {
        match section {
            ReductionParserSection::Frame(FramingParserSection::Marker(token)) => {
                self.push_token(Some(token), outer_class);
            },
            ReductionParserSection::Frame(FramingParserSection::Text(tokens)) => {
                self.push_token(tokens.first(), outer_class);
            },
            ReductionParserSection::Group {
                name,
                open,
                close,
                sections,
                ..
            } => {
                let class = class_in_group(name, outer_class);
                self.push_token(open.as_ref(), class);
                for section in sections {
                    self.push_section(section, class);
                }
                self.push_token(close.as_ref(), class);
            },
        }
    }

    fn push_token(
        &mut self,
        token: Option<&Token>,
        class: Option<TokenClass>,
    ) {
        if let Some(token) = token {
            self.push(token.id, class);
        }
    }
}

fn class_in_group(
    group_name: &str,
    outer_class: Option<TokenClass>,
) -> Option<TokenClass> {
    match group_name {
        GROUP_CHANNEL => None,
        GROUP_REASONING if outer_class == Some(TokenClass::Answer) => Some(TokenClass::Reasoning),
        GROUP_TOOL_CALL if outer_class == Some(TokenClass::Answer) => Some(TokenClass::ToolCall),
        GROUP_TOOL_RESULT if outer_class.is_some() => Some(TokenClass::ToolResult),
        _ => outer_class,
    }
}

fn group_name(section: &ReductionParserSection) -> Option<&str> {
    match section {
        ReductionParserSection::Group {
            name,
            ..
        } => Some(name),
        ReductionParserSection::Frame(_) => None,
    }
}

#[cfg(test)]
#[path = "../../../../unit/chat/hanashi/layout/token_class_change_walk.rs"]
mod tests;
