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
    // Canonical input and first sampled-token index, only while its history is verified.
    continuation_prompt: Option<(String, usize)>,
    tokenizer_decode_ids: Vec<u32>,
    tokenizer_decode_prefix: String,
    tokenizer_decode_prefix_index: usize,
}

impl HanashiEncodingImpl {
    pub fn grammar_trigger(&self) -> Option<&str> {
        self.config.rendering.grammar_trigger(&self.state.messages)
    }

    pub fn image_pad_token_id(&self) -> Option<TokenId> {
        self.tokenizer.token_to_id(self.config.tokens.image_pad_token.as_deref()?)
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
            continuation_prompt: None,
            tokenizer_decode_ids: vec![],
            tokenizer_decode_prefix: "".to_string(),
            tokenizer_decode_prefix_index: 0,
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
        self.continuation_prompt = None;
        self.tokenizer_decode_ids = vec![];
        self.tokenizer_decode_prefix = "".to_string();
        self.tokenizer_decode_prefix_index = 0;
        Ok(())
    }

    fn encode(
        &mut self,
        messages: Self::Input,
    ) -> Result<(), Self::Error> {
        let fresh_input = self.state.tokens.is_empty();
        self.continuation_prompt = None;
        let messages = self.fill_default_content(&messages)?;
        for message in &messages {
            self.validator.validate_next(&message.role)?;
        }
        self.state.messages.extend(messages.clone());

        let text = self.render_messages(&messages, true)?;
        let text_encoding = self.tokenizer.encode(text.as_str(), false).map_err(|_| Error::UnableToEncodeText)?;
        tracing::debug!("Encoded tokens: {:?}", text_encoding.get_ids());
        let has_preamble = self.config.rendering.jinja.preamble_control_key.is_some();
        for token_id in text_encoding.get_ids() {
            let token = self.resolve_token(*token_id, true)?;
            if has_preamble {
                self.push_token_to_parser(&token, true)?;
            }
            self.state.tokens.push(token);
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
            self.parser.reset();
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
        self.continuation_prompt =
            (fresh_input && self.state.text() == text).then_some((text, self.state.tokens.len()));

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
    ) -> Result<String, Error> {
        let bos_token = self.config.tokens.bos_token_id.and_then(|token_id| self.resolve_token(token_id, false).ok());
        let eos_token = self.config.tokens.eos_token_id.and_then(|token_id| self.resolve_token(token_id, false).ok());
        Ok(self.renderer.render(messages, add_preamble, bos_token, eos_token, None)?)
    }

    pub fn tokenize(
        &self,
        text: &str,
    ) -> Result<Vec<TokenId>, Error> {
        let encoding = self.tokenizer.encode(text, false).map_err(|_| Error::UnableToEncodeText)?;
        Ok(encoding.get_ids().to_vec())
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
