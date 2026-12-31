use std::collections::HashSet;

use shoji::{
    traits::backend::token_layout::TokenLayout,
    types::basic::{Token, TokenId},
};
use token_stream_parser::{
    Parser,
    framing::{FramingParserOutput, FramingParserSection},
    reduction::{ReductionParser, ReductionParserConfig},
    token_stream::{TokenLayoutRules, TokenStreamParserError},
    types::Token as ParserToken,
};
use tokenizers::Tokenizer;

use crate::chat::hanashi::{
    Error,
    config::HanashiResolvedConfig,
    layout::{
        token_class_change::TokenClassChanges,
        token_class_rules::{DefaultTokenClassRules, TokenClassRules},
        token_class_rules_inkling::InklingTokenClassRules,
        token_class_rules_llama::LlamaTokenClassRules,
        token_class_rules_muse::MuseTokenClassRules,
    },
    renderer::RendererConfig,
};

enum SplitMarker {
    Absent,
    Found {
        text: String,
        tokens_count: usize,
    },
    Unfinished,
}

pub struct TokenLayoutTracker {
    parser: ReductionParser,
    marker_tokens: HashSet<String>,
    rules: Box<dyn TokenClassRules>,
    changes: TokenClassChanges,
    parsed_tokens_count: usize,
    closed_sections_count: usize,
    closed_changes_count: usize,
    last_parsed_token_id: Option<TokenId>,
    split_marker_tokens: Vec<String>,
    tokens_count: usize,
}

impl TokenLayoutTracker {
    pub(crate) fn new(
        parser_config: ReductionParserConfig,
        marker_tokens: HashSet<String>,
        split_marker_tokens: Vec<String>,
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
            split_marker_tokens,
            tokens_count: 0,
        })
    }

    pub(crate) fn from_config(
        config: &HanashiResolvedConfig,
        tokenizer: &Tokenizer,
    ) -> Result<Self, Error> {
        let (reduction, marker_tokens) = match &config.parsing.token_layout.reduction {
            Some(reduction) => (reduction.clone(), reduction.collect_framing_tokens()),
            None => (config.parsing.reduction.clone(), config.parsing.framing_config().tokens),
        };
        let marker_tokens: HashSet<String> = marker_tokens.into_iter().collect();
        let added_vocabulary = tokenizer.get_added_vocabulary();
        let split_marker_tokens = marker_tokens
            .iter()
            .filter(|marker| !added_vocabulary.is_special_token(marker) && tokenizer.token_to_id(marker).is_some())
            .cloned()
            .collect();
        let rules: Box<dyn TokenClassRules> = match config.parsing.token_layout.rules {
            TokenLayoutRules::Default => Box::new(DefaultTokenClassRules),
            TokenLayoutRules::Inkling => Box::new(InklingTokenClassRules),
            TokenLayoutRules::Llama => Box::new(LlamaTokenClassRules),
            TokenLayoutRules::Muse => Box::new(MuseTokenClassRules),
        };
        Self::new(reduction, marker_tokens, split_marker_tokens, rules)
    }

    pub(crate) fn marker_tokens(&self) -> &HashSet<String> {
        &self.marker_tokens
    }

    pub(crate) fn reset(&mut self) {
        self.parser.reset();
        self.changes = TokenClassChanges::default();
        self.parsed_tokens_count = 0;
        self.closed_sections_count = 0;
        self.closed_changes_count = 0;
        self.last_parsed_token_id = None;
        self.tokens_count = 0;
    }

    pub(crate) fn layout(&self) -> TokenLayout {
        TokenLayout {
            length: self.tokens_count,
            spans: self.changes.spans(self.tokens_count as u32),
        }
    }

    pub(crate) fn update(
        &mut self,
        tokens: &[Token],
        quoted_marker_positions: &HashSet<usize>,
        config: &RendererConfig,
    ) -> Result<(), Error> {
        let last_parsed_token_id =
            self.parsed_tokens_count.checked_sub(1).and_then(|index| tokens.get(index)).map(|token| token.id);
        if last_parsed_token_id != self.last_parsed_token_id {
            self.reset();
        }
        if tokens.len() == self.tokens_count {
            return Ok(());
        }
        self.tokens_count = tokens.len();

        while let Some(token) = tokens.get(self.parsed_tokens_count) {
            let position = self.parsed_tokens_count;
            if quoted_marker_positions.contains(&position) {
                self.push_to_parser(position, token.value.clone(), false, false)?;
                self.parsed_tokens_count += 1;
                continue;
            }

            match self.split_marker_at(&tokens[position..]) {
                SplitMarker::Absent => {
                    self.parse_token(position, token)?;
                    self.parsed_tokens_count += 1;
                },
                SplitMarker::Found {
                    text,
                    tokens_count,
                } => {
                    self.push_to_parser(position, text, false, true)?;
                    self.parsed_tokens_count += tokens_count;
                },
                SplitMarker::Unfinished => break,
            }
        }
        self.last_parsed_token_id =
            self.parsed_tokens_count.checked_sub(1).and_then(|index| tokens.get(index)).map(|token| token.id);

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
        if token.is_special {
            return Ok(());
        }

        let is_marker = self.marker_tokens.contains(&token.value);
        if !is_marker {
            return Ok(());
        }

        self.push_to_parser(position, token.value.clone(), token.is_special, is_marker)
    }

    fn push_to_parser(
        &mut self,
        position: usize,
        value: String,
        is_special: bool,
        is_marker: bool,
    ) -> Result<(), Error> {
        let parser_token = ParserToken {
            id: position as u32,
            value,
            is_special,
        };
        let frame = if is_marker {
            FramingParserOutput::Added(FramingParserSection::Marker(parser_token))
        } else {
            FramingParserOutput::Extended(parser_token)
        };
        self.parser.push(&frame).map_err(TokenStreamParserError::from)?;
        Ok(())
    }

    fn split_marker_at(
        &self,
        tokens: &[Token],
    ) -> SplitMarker {
        let mut text = String::new();
        for (index, token) in tokens.iter().enumerate() {
            if token.is_special || token.value.is_empty() || self.marker_tokens.contains(&token.value) {
                return SplitMarker::Absent;
            }
            text.push_str(&token.value);
            if self.split_marker_tokens.contains(&text) {
                return SplitMarker::Found {
                    text,
                    tokens_count: index + 1,
                };
            }
            if !self.split_marker_tokens.iter().any(|marker| marker.starts_with(&text)) {
                return SplitMarker::Absent;
            }
        }

        SplitMarker::Unfinished
    }
}

#[cfg(test)]
#[path = "../../../../unit/chat/hanashi/layout/token_layout_tracker.rs"]
mod tests;
