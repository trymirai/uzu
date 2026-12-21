pub mod config;
mod continuation;
mod error;
pub mod messages;
mod ordering;
pub mod renderer;
mod token;

use std::{collections::HashSet, sync::Arc};

pub use error::Error;
use shoji::types::{
    basic::{Token, TokenId},
    session::chat::{ChatContentBlock, ChatMessage, ChatModelCapabilities, ChatRole},
};
use token_stream_parser::{
    Parser as _, ParserState as _, reduction::ReductionParserSection, token_stream::TokenStreamParser,
};
use tokenizers::{Tokenizer, step_decode_stream};

use self::{
    config::HanashiResolvedConfig,
    continuation::{FrameStart, PromptRecord},
    messages::streamed::{Content as StreamedContent, Message as StreamedMessage, Section as StreamedSection},
    ordering::Validator,
};
use crate::{
    Encoding as EncodingTrait,
    chat::{
        Completion, State, SynchronizationError, SynchronizationResult,
        hanashi::{config::HanashiConfig, messages::rendered::FieldConfig, renderer::Renderer, token::ToParserToken},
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

    state: State,
    prompt: Option<PromptRecord>,
    flushed_partial: bool,
    decoder: DecoderWindow,
    #[cfg(test)]
    full_encodings: Arc<std::sync::atomic::AtomicUsize>,
}

impl HanashiEncodingImpl {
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

    pub fn new(
        config: HanashiConfig,
        tokenizer: Arc<Tokenizer>,
    ) -> Result<Self, Error> {
        let resolved_config = config.resolve()?;
        let parser = TokenStreamParser::new(resolved_config.parsing.clone())?;
        let framing_tokens = resolved_config.parsing.framing_config().tokens.into_iter().collect();
        let renderer = Renderer::new(resolved_config.rendering.clone());
        let validator = Validator::new(resolved_config.ordering.clone());
        Ok(Self {
            capabilities: config.capabilities()?,
            config: resolved_config,
            tokenizer,
            parser,
            framing_tokens,
            pending_framing_tokens: Vec::new(),
            renderer,
            validator,
            state: State::default(),
            prompt: None,
            flushed_partial: false,
            decoder: DecoderWindow::default(),
            #[cfg(test)]
            full_encodings: Arc::default(),
        })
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
        self.state = State::default();
        self.prompt = None;
        self.flushed_partial = false;
        self.decoder = DecoderWindow::default();
        Ok(())
    }

    fn encode(
        &mut self,
        messages: Self::Input,
    ) -> Result<(), Self::Error> {
        self.encode_prompt(&messages, None).map(|_| ())
    }

    fn decode(
        &mut self,
        token_ids: Self::Output,
    ) -> Result<(), Self::Error> {
        for token_id in &token_ids {
            let token = self.decoder.resolve(&self.tokenizer, *token_id)?;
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
    fn encode_prompt(
        &mut self,
        messages: &[ChatMessage],
        previous: Option<(&Self, Completion)>,
    ) -> Result<Option<usize>, Error> {
        let messages = self.fill_default_content(messages)?;
        for message in &messages {
            self.validator.validate_next(&message.role)?;
        }
        self.state.messages.extend(messages.clone());

        let (text, sentinel) = self.render_messages(&messages, true)?;
        #[cfg(test)]
        self.full_encodings.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let token_ids = self.tokenize_rendered(&text, sentinel.as_deref())?;
        tracing::debug!(tokens = token_ids.len(), "Encoded chat prompt");
        let has_preamble = self.config.rendering.jinja.preamble_control_key.is_some();
        let pad = self.image_pad_token_id();
        let mut pads = Vec::new();
        let plain = self.restore_literals(text, sentinel.as_deref());
        let mut offset = 0;
        let mut round_trip = true;
        let mut frames = Vec::new();
        for token_id in token_ids {
            let token = self.decoder.resolve(&self.tokenizer, token_id)?;
            if Some(token.id) == pad {
                pads.push(offset);
            }
            if has_preamble {
                let section = self.parser.reduction().state().sections.len();
                self.push_token_to_parser(&token, true)?;
                // A literal opener can push a nested group without opening a root.
                let roots = &self.parser.reduction().state().sections;
                if token.is_special
                    && roots.len() == section + 1
                    && matches!(&roots[section], ReductionParserSection::Group {open: Some(open), ..} if open.id == token.id)
                {
                    frames.push(FrameStart {
                        byte: offset,
                        token: self.state.tokens.len(),
                        section,
                    });
                }
            }
            let end = offset + token.value.len();
            round_trip &= plain.get(offset..end) == Some(token.value.as_str());
            offset = end;
            self.state.tokens.push(token);
        }

        // Capture the canonical prompt and inspect the previous turn while the
        // parser still contains history. No second full tokenization or replay.
        let opener =
            frames.last().copied().filter(|start| start.section + 1 == self.parser.reduction().state().sections.len());
        if round_trip && offset == plain.len() && self.decoder_clean() && (!has_preamble || opener.is_some()) {
            self.prompt = Some(PromptRecord {
                canonical: plain,
                image_pad_offsets: pads,
                input_messages: messages.len(),
                sample_start: self.state.tokens.len(),
                opener,
            });
        } else {
            self.prompt = None;
        }
        let cut = previous.and_then(|(live, reason)| live.find_cut(self, reason, &frames));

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
            self.parser.reset();
            if let Some(record) = &mut self.prompt
                && let Some(start) = &mut record.opener
            {
                start.section = 0;
            }
            for token in &prompt_tokens {
                self.parser.push_bulk(token)?;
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

        // A shared model/tool frame can end with just the tool result. Keep
        // its accepted ID, structured value and images instead of a parsed echo.
        if self.state.messages.len() == messages.len()
            && let (Some(input), Some(last)) = (messages.last(), self.state.messages.last_mut())
            && matches!(input.role, ChatRole::Tool {})
            && input.role == last.role
        {
            *last = input.clone();
        }
        // Some templates expose their fixed separator as whitespace. The
        // generation frame must otherwise be a single, empty assistant slot.
        let after_user = matches!(messages.last(), Some(m) if matches!(m.role, ChatRole::User {}));
        let fresh_reply = matches!(self.state.messages.get(messages.len()..), Some([reply])
            if matches!(reply.role, ChatRole::Assistant {})
                && reply.content.iter().all(|block|
                    matches!(block, ChatContentBlock::Text { value } if value.trim().is_empty())));
        if !self.state.messages.starts_with(&messages) || (after_user && !fresh_reply) {
            self.prompt = None;
            return Ok(None);
        }
        Ok(cut)
    }

    fn render_messages(
        &self,
        messages: &[ChatMessage],
        add_preamble: bool,
    ) -> Result<(String, Option<String>), Error> {
        let bos_token = self.config.tokens.bos_token_id.and_then(|id| self.resolve_marker(id).ok());
        let eos_token = self.config.tokens.eos_token_id.and_then(|id| self.resolve_marker(id).ok());
        Ok(self.renderer.render_escaping(
            messages,
            add_preamble,
            bos_token,
            eos_token,
            None,
            self.config.tokens.image_pad_token.as_deref(),
            None,
        )?)
    }

    pub fn tokenize(
        &self,
        text: &str,
    ) -> Result<Vec<TokenId>, Error> {
        let encoding = self.tokenizer.encode(text, false).map_err(|_| Error::UnableToEncodeText)?;
        Ok(encoding.get_ids().to_vec())
    }

    fn tokenize_rendered(
        &self,
        text: &str,
        sentinel: Option<&str>,
    ) -> Result<Vec<TokenId>, Error> {
        let (Some(sentinel), Some(pad)) = (sentinel, self.config.tokens.image_pad_token.as_deref()) else {
            return self.tokenize(text);
        };
        if !text.contains(sentinel) {
            return self.tokenize(text);
        }
        let literal_ids = self.tokenize_literal(pad)?;
        let mut ids = Vec::new();
        for (index, piece) in text.split(sentinel).enumerate() {
            if index > 0 {
                ids.extend_from_slice(&literal_ids);
            }
            if !piece.is_empty() {
                ids.extend(self.tokenize(piece)?);
            }
        }
        Ok(ids)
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

    fn push_token_to_parser(
        &mut self,
        token: &Token,
        defer_extraction: bool,
    ) -> Result<(), Error> {
        if token.is_special && !self.framing_tokens.contains(&token.value) {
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

    /// Template and framing markers never advance the stream's decoder.
    fn resolve_marker(
        &self,
        id: TokenId,
    ) -> Result<Token, Error> {
        let value = self.tokenizer.decode(&[id], false).map_err(|_| Error::UnableToDecodeToken)?;
        let is_special = self.tokenizer.get_added_vocabulary().is_special_token(&value);
        Ok(Token {
            id,
            value,
            is_special,
        })
    }
}

/// The tokenizer keeps just enough preceding IDs and decoded bytes to
/// disambiguate the next token, including incomplete Unicode sequences.
#[derive(Default, Clone, PartialEq)]
struct DecoderWindow {
    ids: Vec<TokenId>,
    prefix: String,
    prefix_index: usize,
}

impl DecoderWindow {
    fn resolve(
        &mut self,
        tokenizer: &Tokenizer,
        token_id: TokenId,
    ) -> Result<Token, Error> {
        let value = step_decode_stream(
            tokenizer,
            vec![token_id],
            false,
            &mut self.ids,
            &mut self.prefix,
            &mut self.prefix_index,
        )
        .map_err(|_| Error::UnableToDecodeToken)?
        .unwrap_or_default();
        let is_special = tokenizer.get_added_vocabulary().is_special_token(&value);
        Ok(Token {
            id: token_id,
            value,
            is_special,
        })
    }
}
