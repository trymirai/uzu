use shoji::{traits::backend::token_layout::TokenClass, types::session::chat::ChatRole};
use token_stream_parser::reduction::ReductionParserSection;

use crate::chat::hanashi::{layout::token_class_rules::TokenClassRules, renderer::RendererConfig};

pub(crate) struct InklingTokenClassRules;

impl TokenClassRules for InklingTokenClassRules {
    fn message_class(
        &self,
        message: &ReductionParserSection,
        config: &RendererConfig,
    ) -> Option<TokenClass> {
        let ReductionParserSection::Group {
            name,
            ..
        } = message
        else {
            return None;
        };

        match config.get_role_by_name(name) {
            ChatRole::Assistant {} => Some(TokenClass::Answer),
            ChatRole::Custom {
                ..
            } => None,
            ChatRole::Developer {} | ChatRole::System {} => Some(TokenClass::System),
            ChatRole::Tool {} => Some(TokenClass::ToolResult),
            ChatRole::User {} => Some(TokenClass::User),
        }
    }
}

#[cfg(test)]
#[path = "../../../../unit/chat/hanashi/layout/token_class_rules_inkling.rs"]
mod tests;
