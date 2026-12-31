pub mod config;
mod continuation;
mod error;
mod layout;
pub mod messages;
mod ordering;
pub mod renderer;
mod token;

use std::{collections::HashSet, sync::Arc};

pub use error::Error;
use shoji::{
    traits::backend::token_layout::TokenLayout,
    types::{
        basic::{Token, TokenId},
        session::chat::{ChatContentBlock, ChatMessage, ChatModelCapabilities, ChatRole},
    },
};
use token_stream_parser::{Parser as _, ParserState as _, token_stream::TokenStreamParser};
use tokenizers::{Tokenizer, step_decode_stream};

use self::{
    config::HanashiResolvedConfig,
    messages::streamed::{Content as StreamedContent, Message as StreamedMessage, Section as StreamedSection},
    ordering::Validator,
};
use crate::{
    Encoding as EncodingTrait,
    chat::{
        State, SynchronizationError, SynchronizationResult,
        hanashi::{
            config::HanashiConfig,
            layout::TokenLayoutTracker,
            messages::rendered::FieldConfig,
            renderer::{RenderedPrompt, Renderer},
            token::ToParserToken,
        },
    },
};

pub struct HanashiEncodingImpl {
    capabilities: ChatModelCapabilities,
    config: HanashiResolvedConfig,
    tokenizer: Arc<Tokenizer>,
    parser: TokenStreamParser,
    framing_tokens: HashSet<String>,
    pending_framing_tokens: Vec<Token>,
    renderer: Renderer,
    validator: Validator,
    token_layout_tracker: TokenLayoutTracker,
    quotable_markers: Vec<String>,
    quoted_marker_positions: HashSet<usize>,
    has_unknown_quotes: bool,

    state: State,
    tokenizer_decode_ids: Vec<u32>,
    tokenizer_decode_prefix: String,
    tokenizer_decode_prefix_index: usize,
}

impl HanashiEncodingImpl {
    pub fn new(
        config: HanashiConfig,
        tokenizer: Arc<Tokenizer>,
    ) -> Result<Self, Error> {
        let resolved_config = config.resolve()?;
        let parser = TokenStreamParser::new(resolved_config.parsing.clone())?;
        let framing_tokens: HashSet<String> = resolved_config.parsing.framing_config().tokens.into_iter().collect();
        let renderer = Renderer::new(resolved_config.rendering.clone());
        let validator = Validator::new(resolved_config.ordering.clone());
        let token_layout_tracker = TokenLayoutTracker::from_config(&resolved_config, &tokenizer)?;
        let quotable_markers = token_layout_tracker.marker_tokens().union(&framing_tokens).cloned().collect();
        Ok(Self {
            capabilities: config.capabilities()?,
            config: resolved_config,
            tokenizer,
            parser,
            framing_tokens,
            pending_framing_tokens: Vec::new(),
            renderer,
            validator,
            token_layout_tracker,
            quotable_markers,
            quoted_marker_positions: HashSet::new(),
            has_unknown_quotes: false,
            state: State::default(),
            tokenizer_decode_ids: vec![],
            tokenizer_decode_prefix: "".to_string(),
            tokenizer_decode_prefix_index: 0,
        })
    }

    pub fn grammar_trigger(&self) -> Option<&str> {
        self.config.rendering.grammar_trigger(&self.state.messages)
    }

    pub fn image_pad_token_id(&self) -> Option<TokenId> {
        self.tokenizer.token_to_id(self.config.tokens.image_pad_token.as_deref()?)
    }

    pub fn ordered_messages<'a>(
        &self,
        messages: &'a [ChatMessage],
    ) -> Vec<&'a ChatMessage> {
        self.renderer.ordered_messages(messages)
    }

    pub fn token_layout(&mut self) -> Result<TokenLayout, Error> {
        if self.has_unknown_quotes {
            return Ok(TokenLayout {
                length: self.state.tokens.len(),
                spans: Vec::new(),
            });
        }
        self.token_layout_tracker.update(&self.state.tokens, &self.quoted_marker_positions, &self.config.rendering)?;
        Ok(self.token_layout_tracker.layout())
    }
}

impl EncodingTrait for HanashiEncodingImpl {
    type Config = HanashiConfig;
    type Input = Vec<ChatMessage>;
    type Output = Vec<TokenId>;
    type State = State;
    type Error = Error;

    fn state(&self) -> &Self::State {
        &self.state
    }

    fn reset(&mut self) -> Result<(), Self::Error> {
        self.parser.reset();
        self.pending_framing_tokens.clear();
        self.validator.reset();
        self.token_layout_tracker.reset();
        self.quoted_marker_positions.clear();
        self.has_unknown_quotes = false;
        self.state = State::default();
        self.tokenizer_decode_ids = vec![];
        self.tokenizer_decode_prefix = "".to_string();
        self.tokenizer_decode_prefix_index = 0;
        Ok(())
    }

    fn encode(
        &mut self,
        messages: Self::Input,
    ) -> Result<(), Self::Error> {
        let messages = self.fill_default_content(&messages)?;
        for message in &messages {
            self.validator.validate_next(&message.role)?;
        }
        self.state.messages.extend(messages.clone());

        let prompt = self.render_messages(&messages, true, None, true)?;
        let (token_ids, token_offsets) = self.tokenize_rendered(&prompt.text, prompt.sentinel.as_deref())?;
        self.remember_quoted_markers(&token_offsets, 0, prompt.quoted_marker_offsets);
        tracing::debug!("Encoded tokens: {:?}", token_ids);
        let has_preamble = self.config.rendering.jinja.preamble_control_key.is_some();
        let first_position = self.state.tokens.len();
        for token_id in &token_ids {
            let token = self.resolve_token(*token_id, true)?;
            self.state.tokens.push(token);
        }
        if has_preamble {
            for position in first_position..self.state.tokens.len() {
                self.push_prompt_token_to_parser(position)?;
            }
        }

        if !has_preamble {
            self.parser.reset();
            self.validator.validate_next(&ChatRole::Assistant {})?;
            self.state.messages.push(ChatMessage::assistant());
        } else if self.state.messages.last().is_some_and(|message| message.role != (ChatRole::Tool {})) {
            // Parse from the generation prompt's open frame. Re-parsing history
            // can reinterpret literal markup as tool results or merge assistant
            // turns, so it must not determine the boundary of the new reply.
            // Tool continuations can share a frame with the preceding call and
            // result (e.g. FunctionGemma), and still need that parser context.
            let prompt_tokens: Vec<_> = self
                .parser
                .reduction()
                .state()
                .sections
                .last()
                .ok_or(SynchronizationError::Desynchronization)?
                .tokens()
                .into_iter()
                .cloned()
                .collect();
            // The tokens of the frame are the last ones parsed. Those parsed before this call quote nothing.
            let quotes: Vec<bool> = (first_position..self.state.tokens.len())
                .filter(|&position| self.is_parsed(&self.state.tokens[position]))
                .map(|position| self.is_quoted_marker(position))
                .collect();
            let mut prompt_quotes = vec![false; prompt_tokens.len().saturating_sub(quotes.len())];
            prompt_quotes.extend(&quotes[quotes.len().saturating_sub(prompt_tokens.len())..]);
            self.parser.reset();
            for (token, is_quoted_marker) in prompt_tokens.iter().zip(prompt_quotes) {
                if is_quoted_marker {
                    self.parser.push_bulk_text(token)?;
                } else {
                    self.parser.push_bulk(token)?;
                }
            }

            // Reserve a separate reply so synchronization preserves the final history message.
            self.validator.validate_next(&ChatRole::Assistant {})?;
            self.state.messages.push(ChatMessage::assistant());
        }

        // Set tool context after any parser reset, before extraction uses it.
        let tools_declared = self
            .state
            .messages
            .iter()
            .any(|message| message.content.iter().any(|block| matches!(block, ChatContentBlock::Tools { .. })));
        if tools_declared {
            self.parser.set_variable("tools", serde_json::Value::Bool(true));
        }

        self.parser.flush_extraction();
        self.update_messages_from_parser_state()?;

        Ok(())
    }

    fn decode(
        &mut self,
        token_ids: Self::Output,
    ) -> Result<(), Self::Error> {
        for token_id in &token_ids {
            let token = self.resolve_token(*token_id, true)?;
            self.push_decoded_token(&token)?;
            self.state.tokens.push(token);
        }

        self.parser.flush_extraction();
        self.update_messages_from_parser_state()?;
        Ok(())
    }

    fn supports_tool_calls(&self) -> bool {
        self.capabilities.supports_tools
    }

    fn supports_multiple_tool_calls(&self) -> bool {
        self.capabilities.supports_multiple_tool_calls
    }
}

impl HanashiEncodingImpl {
    fn render_messages(
        &mut self,
        messages: &[ChatMessage],
        add_preamble: bool,
        forced_sentinel: Option<&str>,
        find_quoted_markers: bool,
    ) -> Result<RenderedPrompt, Error> {
        let bos_token = self.config.tokens.bos_token_id.and_then(|token_id| self.resolve_token(token_id, false).ok());
        let eos_token = self.config.tokens.eos_token_id.and_then(|token_id| self.resolve_token(token_id, false).ok());
        let quotable_markers: &[String] = if find_quoted_markers {
            &self.quotable_markers
        } else {
            &[]
        };
        Ok(self.renderer.render_escaping(
            messages,
            add_preamble,
            bos_token,
            eos_token,
            None,
            self.config.tokens.image_pad_token.as_deref(),
            forced_sentinel,
            quotable_markers,
        )?)
    }

    /// Remembers the positions of the tokens to add that begin at `quoted_marker_offsets` of the rendered text.
    /// `text_offset` is where the text of these tokens begins in it.
    fn remember_quoted_markers(
        &mut self,
        token_offsets: &[usize],
        text_offset: usize,
        quoted_marker_offsets: Option<HashSet<usize>>,
    ) {
        let Some(quoted_marker_offsets) = quoted_marker_offsets else {
            self.has_unknown_quotes = true;
            return;
        };
        let first_position = self.state.tokens.len();
        for (index, token_offset) in token_offsets.iter().enumerate() {
            if quoted_marker_offsets.contains(&(text_offset + token_offset)) {
                self.quoted_marker_positions.insert(first_position + index);
            }
        }
    }

    pub fn tokenize(
        &self,
        text: &str,
    ) -> Result<Vec<TokenId>, Error> {
        let encoding = self.tokenizer.encode(text, false).map_err(|_| Error::UnableToEncodeText)?;
        Ok(encoding.get_ids().to_vec())
    }

    /// Returns the tokens of `text` and the offset in `text` where each of them begins.
    fn tokenize_rendered(
        &self,
        text: &str,
        sentinel: Option<&str>,
    ) -> Result<(Vec<TokenId>, Vec<usize>), Error> {
        let sentinel = sentinel.filter(|sentinel| text.contains(sentinel));
        let (pieces, literal_ids) = match (sentinel, self.config.tokens.image_pad_token.as_deref()) {
            (Some(sentinel), Some(pad)) => (text.split(sentinel).collect(), self.tokenize_literal(pad)?),
            _ => (vec![text], Vec::new()),
        };
        let mut ids = Vec::new();
        let mut offsets = Vec::new();
        let mut piece_offset = 0;
        for (index, piece) in pieces.into_iter().enumerate() {
            if index > 0 {
                ids.extend_from_slice(&literal_ids);
                offsets.resize(ids.len(), piece_offset);
                piece_offset += sentinel.map_or(0, str::len);
            }
            let encoding = self.tokenizer.encode(piece, false).map_err(|_| Error::UnableToEncodeText)?;
            ids.extend_from_slice(encoding.get_ids());
            offsets.extend(encoding.get_offsets().iter().map(|(start, _)| piece_offset + start));
            piece_offset += piece.len();
        }
        Ok((ids, offsets))
    }

    /// Tokenizes a special-token string as ordinary text by splitting it across a UTF-8 char
    /// boundary so the tokenizer cannot match the added special token.
    fn tokenize_literal(
        &self,
        literal: &str,
    ) -> Result<Vec<TokenId>, Error> {
        let mid = literal.len() / 2;
        let split = literal
            .char_indices()
            .map(|(index, _)| index)
            .filter(|&index| index > 0 && index < literal.len())
            .min_by_key(|&index| index.abs_diff(mid));
        let Some(split) = split else {
            return self.tokenize(literal);
        };
        let mut ids = self.tokenize(&literal[..split])?;
        ids.extend(self.tokenize(&literal[split..])?);
        Ok(ids)
    }

    fn is_parsed(
        &self,
        token: &Token,
    ) -> bool {
        !token.is_special || self.framing_tokens.contains(&token.value)
    }

    fn is_quoted_marker(
        &self,
        position: usize,
    ) -> bool {
        self.quoted_marker_positions.contains(&position)
            && self.framing_tokens.contains(&self.state.tokens[position].value)
    }

    /// Parses the token of the prompt at `position`: a marker that a message quotes is text.
    fn push_prompt_token_to_parser(
        &mut self,
        position: usize,
    ) -> Result<(), Error> {
        let token = self.state.tokens[position].clone();
        if self.is_quoted_marker(position) {
            self.parser.push_bulk_text(&token.to_parser_token())?;
            return Ok(());
        }
        self.push_token_to_parser(&token, true)
    }

    fn push_token_to_parser(
        &mut self,
        token: &Token,
        defer_extraction: bool,
    ) -> Result<(), Error> {
        if !self.is_parsed(token) {
            return Ok(());
        }
        let parser_token = token.clone().to_parser_token();
        if defer_extraction {
            self.parser.push_bulk(&parser_token)?;
        } else {
            self.parser.push(&parser_token)?;
        }
        Ok(())
    }

    fn fill_default_content(
        &self,
        messages: &[ChatMessage],
    ) -> Result<Vec<ChatMessage>, Error> {
        let mut modified_messages = Vec::new();
        for message in messages {
            let mut modified_message = message.clone();
            if let Some(role_config) = self.config.rendering.rendering.get(&modified_message.role) {
                for (_, field) in role_config.message.iter().chain(role_config.context.iter()) {
                    if !field.required {
                        continue;
                    }

                    if let FieldConfig::Unique {
                        block,
                        allowed_values: Some(allowed_values),
                        ..
                    } = &field.config
                    {
                        if !allowed_values.len() == 1 {
                            continue;
                        }
                        if let Some(expected_value) =
                            allowed_values.first().cloned().and_then(|value| value.as_str().map(|s| s.to_string()))
                            && !modified_message.content.iter().any(|message_block| message_block.get_type() == *block)
                        {
                            modified_message.content.insert(
                                0,
                                ChatContentBlock::Text {
                                    value: expected_value,
                                },
                            );
                        }
                    }
                }
            }
            modified_messages.push(modified_message);
        }
        Ok(modified_messages)
    }

    fn message_from_sections(
        sections: Vec<StreamedSection>,
        role: ChatRole,
        preserve_whitespace: bool,
    ) -> ChatMessage {
        ChatMessage::from(StreamedMessage {
            role,
            content: Some(StreamedContent::Sections(sections)),
            preserve_whitespace,
        })
    }

    fn update_messages_from_parser_state(&mut self) -> Result<(), Error> {
        let value = self.parser.state().value.clone();
        let messages =
            serde_json::from_value::<Vec<StreamedMessage>>(value).map_err(|_| Error::InvalidStreamedContent)?;
        let rendering_config = &self.config.rendering;

        let mut streamed_messages: Vec<ChatMessage> = Vec::new();
        for msg in messages {
            let role = rendering_config.get_role_by_name(&msg.role.to_string());
            // templates may render tool results inside another role's turn (e.g. qwen renders them as `<|im_start|>user\n<tool_response>...`,
            // functiongemma keeps calls, responses and the follow-up reply in one model turn),
            // so tool result sections are split into standalone tool messages in stream order
            match msg.content {
                Some(StreamedContent::Sections(sections))
                    if sections.iter().any(|section| {
                        matches!(
                            section,
                            StreamedSection::ToolCallResult {
                                value: Some(serde_json::Value::Object(_))
                            }
                        )
                    }) =>
                {
                    let mut pending: Vec<StreamedSection> = Vec::new();
                    for section in sections {
                        if matches!(
                            section,
                            StreamedSection::ToolCallResult {
                                value: Some(serde_json::Value::Object(_))
                            }
                        ) {
                            let message = Self::message_from_sections(
                                std::mem::take(&mut pending),
                                role.clone(),
                                msg.preserve_whitespace,
                            );
                            if !message.content.is_empty() {
                                streamed_messages.push(message);
                            }
                            streamed_messages.push(Self::message_from_sections(
                                vec![section],
                                ChatRole::Tool {},
                                msg.preserve_whitespace,
                            ));
                        } else {
                            pending.push(section);
                        }
                    }
                    let message = Self::message_from_sections(pending, role.clone(), msg.preserve_whitespace);
                    if !message.content.is_empty() {
                        streamed_messages.push(message);
                    }
                },
                content => {
                    let mut message = ChatMessage::from(StreamedMessage {
                        role: role.clone(),
                        content,
                        preserve_whitespace: msg.preserve_whitespace,
                    });
                    if !message.content.is_empty()
                        && message.content.iter().all(|block| matches!(block, ChatContentBlock::ToolCallResult { .. }))
                    {
                        message.role = ChatRole::Tool {};
                    }
                    streamed_messages.push(message);
                },
            }
        }

        let result = self.state.synchronize_messages(&streamed_messages)?;
        if result == SynchronizationResult::Inserted {
            let last_message = self.state.messages.last().ok_or(SynchronizationError::Desynchronization)?;
            self.validator.validate_next(&last_message.role)?;
        }

        Ok(())
    }

    fn resolve_token(
        &mut self,
        token_id: TokenId,
        from_stream: bool,
    ) -> Result<Token, Error> {
        let value = if from_stream {
            step_decode_stream(
                &self.tokenizer,
                vec![token_id],
                false,
                &mut self.tokenizer_decode_ids,
                &mut self.tokenizer_decode_prefix,
                &mut self.tokenizer_decode_prefix_index,
            )
            .map_err(|_| Error::UnableToDecodeToken)?
            .unwrap_or("".to_string())
        } else {
            self.tokenizer.decode(&[token_id], false).map_err(|_| Error::UnableToDecodeToken)?
        };
        let is_special = self.tokenizer.get_added_vocabulary().is_special_token(&value);
        Ok(Token {
            id: token_id,
            value,
            is_special,
        })
    }
}

#[cfg(test)]
#[path = "../../../unit/chat/hanashi/mod.rs"]
mod tests;
