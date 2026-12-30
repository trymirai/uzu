use std::collections::HashSet;

use shoji::{
    traits::backend::token_layout::TokenLayout,
    types::basic::{Token, TokenId},
};
use token_stream_parser::{
    Parser,
    framing::{FramingParserOutput, FramingParserSection},
    reduction::{ReductionParser, ReductionParserConfig},
    token_stream::TokenStreamParserError,
    types::Token as ParserToken,
};

use crate::chat::hanashi::{
    Error,
    config::HanashiResolvedConfig,
    layout::{
        token_class_change::TokenClassChanges,
        token_class_rules::{DefaultTokenClassRules, TokenClassRules},
    },
    renderer::RendererConfig,
};

pub struct TokenLayoutTracker {
    parser: ReductionParser,
    marker_tokens: HashSet<String>,
    rules: Box<dyn TokenClassRules>,
    changes: TokenClassChanges,
    parsed_tokens_count: usize,
    closed_sections_count: usize,
    closed_changes_count: usize,
    last_parsed_token_id: Option<TokenId>,
}

impl TokenLayoutTracker {
    pub(crate) fn new(
        parser_config: ReductionParserConfig,
        marker_tokens: HashSet<String>,
        rules: Box<dyn TokenClassRules>,
    ) -> Result<Self, Error> {
        let parser = ReductionParser::new(parser_config).map_err(TokenStreamParserError::from)?;
        let changes = TokenClassChanges::default();
        Ok(Self {
            parser,
            marker_tokens,
            rules,
            changes,
            parsed_tokens_count: 0,
            closed_sections_count: 0,
            closed_changes_count: 0,
            last_parsed_token_id: None,
        })
    }

    pub(crate) fn from_config(config: &HanashiResolvedConfig) -> Result<Self, Error> {
        Self::new(
            config.parsing.reduction.clone(),
            config.parsing.framing_config().tokens.into_iter().collect(),
            Box::new(DefaultTokenClassRules),
        )
    }

    pub(crate) fn reset(&mut self) {
        self.parser.reset();
        self.changes = TokenClassChanges::default();
        self.parsed_tokens_count = 0;
        self.closed_sections_count = 0;
        self.closed_changes_count = 0;
        self.last_parsed_token_id = None;
    }

    pub(crate) fn layout(&self) -> TokenLayout {
        TokenLayout {
            length: self.parsed_tokens_count,
            spans: self.changes.spans(self.parsed_tokens_count as u32),
        }
    }

    pub(crate) fn update(
        &mut self,
        tokens: &[Token],
        config: &RendererConfig,
    ) -> Result<(), Error> {
        let last_parsed_token_id =
            self.parsed_tokens_count.checked_sub(1).and_then(|index| tokens.get(index)).map(|token| token.id);
        if last_parsed_token_id != self.last_parsed_token_id {
            self.reset();
        }
        if tokens.len() == self.parsed_tokens_count {
            return Ok(());
        }

        let new_tokens_iter = tokens.iter().enumerate().skip(self.parsed_tokens_count);
        for (position, token) in new_tokens_iter {
            self.parse_token(position, token)?;
            self.parsed_tokens_count = position + 1;
        }
        self.last_parsed_token_id = tokens.last().map(|token| token.id);

        let sections = &self.parser.state().sections;
        let open_section_index = sections.len().saturating_sub(1);
        self.changes.truncate(self.closed_changes_count);
        for section in &sections[self.closed_sections_count..open_section_index] {
            self.changes.push_message(section, self.rules.as_ref(), config);
        }

        self.closed_sections_count = open_section_index;
        self.closed_changes_count = self.changes.len();

        if let Some(section) = sections.last() {
            self.changes.push_message(section, self.rules.as_ref(), config);
        }

        Ok(())
    }

    fn parse_token(
        &mut self,
        position: usize,
        token: &Token,
    ) -> Result<(), Error> {
        let is_marker = self.marker_tokens.contains(&token.value);
        if token.is_special && !is_marker {
            return Ok(());
        }

        let parser_token = ParserToken {
            id: position as u32,
            value: token.value.clone(),
            is_special: token.is_special,
        };
        let frame = if is_marker {
            FramingParserOutput::Added(FramingParserSection::Marker(parser_token))
        } else {
            FramingParserOutput::Extended(parser_token)
        };
        self.parser.push(&frame).map_err(TokenStreamParserError::from)?;

        Ok(())
    }
}

#[cfg(test)]
#[path = "../../../../unit/chat/hanashi/layout/token_layout_tracker.rs"]
mod tests;
