use std::{borrow::Cow, collections::HashSet};

use shoji::types::{
    basic::TokenId,
    session::chat::{ChatContentBlock, ChatMessage, ChatRole},
};
use token_stream_parser::{Parser as _, reduction::ReductionParserSection, token_stream::TokenStreamParser};

use super::{Error, HanashiEncodingImpl, config::HanashiConfig};

impl HanashiEncodingImpl {
    /// Append a rendered continuation without replacing any sampled prefix token IDs.
    /// Returns None without changing state when the history or message boundary is incompatible.
    pub fn try_append(
        &mut self,
        messages: &[ChatMessage],
    ) -> Result<Option<Vec<TokenId>>, Error> {
        let previous_len = self.state.messages.len();
        if messages.len() <= previous_len
            || !messages.last().is_some_and(|message| matches!(message.role, ChatRole::User {} | ChatRole::Tool {}))
            || !self.state.messages.last().is_some_and(|message| {
                matches!(message.role, ChatRole::Assistant {})
                    && !message.content.iter().any(|block| matches!(block, ChatContentBlock::ToolCallCandidate { .. }))
            })
        {
            return Ok(None);
        }

        let has_preamble = self.config.rendering.jinja.preamble_control_key.is_some();
        let Some(last) = self.state.tokens.last().filter(|token| token.is_special) else {
            return Ok(None);
        };
        let boundary = if has_preamble {
            let Some((group, close)) = Self::completed_boundary(&self.parser) else {
                return Ok(None);
            };
            if last.id != close.id || last.value != close.value {
                return Ok(None);
            }
            Some((group.to_string(), close.value.clone()))
        } else if Some(last.id) == self.config.tokens.eos_token_id {
            None
        } else {
            return Ok(None);
        };
        let close = last.value.clone();

        let previous = self.fill_default_content(&self.state.messages)?;
        let messages = self.fill_default_content(messages)?;
        let rendered_next = self.render_messages(&messages, true, None, true)?;
        let mut rendered_prev = self.render_messages(&previous, false, rendered_next.sentinel.as_deref(), true)?;

        if let Some(boundary) = boundary {
            let prefix_end = self.rendered_boundary(
                &rendered_prev.text,
                &boundary,
                rendered_next.sentinel.as_deref(),
                rendered_prev.quoted_marker_offsets,
            )?;
            let Some(prefix_end) = prefix_end else {
                return Ok(None);
            };
            rendered_prev.text.truncate(prefix_end);
        } else if !rendered_prev.text.ends_with(&close) {
            return Ok(None);
        }
        let Some(suffix) = rendered_next.text.strip_prefix(&rendered_prev.text) else {
            return Ok(None);
        };

        let (suffix_ids, suffix_offsets) = self.tokenize_rendered(suffix, rendered_next.sentinel.as_deref())?;
        if suffix_ids.is_empty() {
            return Ok(None);
        }

        // Build the candidate separately: parsing/validation errors must not damage the
        // encoding that still describes the live backend. Replay the exact cached tokens.
        let mut candidate = self.empty_copy()?;
        for message in &messages {
            candidate.validator.validate_next(&message.role)?;
        }
        if messages
            .iter()
            .any(|message| message.content.iter().any(|block| matches!(block, ChatContentBlock::Tools { .. })))
        {
            candidate.parser.set_variable("tools", serde_json::Value::Bool(true));
        }
        candidate.state.messages = messages;
        candidate.state.tokens = self.state.tokens.clone();
        candidate.quoted_marker_positions = self.quoted_marker_positions.clone();
        candidate.has_unknown_quotes = self.has_unknown_quotes;
        candidate.remember_quoted_markers(
            &suffix_offsets,
            rendered_prev.text.len(),
            rendered_next.quoted_marker_offsets,
        );
        if has_preamble {
            for position in 0..candidate.state.tokens.len() {
                candidate.push_prompt_token_to_parser(position)?;
            }
        } else {
            candidate.validator.validate_next(&ChatRole::Assistant {})?;
            candidate.state.messages.push(ChatMessage::assistant());
        }
        candidate.tokenizer_decode_ids = self.tokenizer_decode_ids.clone();
        candidate.tokenizer_decode_prefix = self.tokenizer_decode_prefix.clone();
        candidate.tokenizer_decode_prefix_index = self.tokenizer_decode_prefix_index;
        for id in &suffix_ids {
            let token = candidate.resolve_token(*id, true)?;
            candidate.state.tokens.push(token);
            if has_preamble {
                candidate.push_prompt_token_to_parser(candidate.state.tokens.len() - 1)?;
            }
        }
        candidate.parser.flush_extraction();
        candidate.update_messages_from_parser_state()?;
        std::mem::swap(&mut candidate.token_layout_tracker, &mut self.token_layout_tracker);
        *self = candidate;

        Ok(Some(suffix_ids))
    }

    fn empty_copy(&self) -> Result<Self, Error> {
        Self::new(
            HanashiConfig::Custom {
                config: self.config.clone(),
            },
            self.tokenizer.clone(),
        )
    }

    /// Locate the canonical counterpart of the sampled message's closing marker.
    /// Template-owned whitespace after that marker belongs to the new suffix.
    fn rendered_boundary(
        &self,
        text: &str,
        boundary: &(String, String),
        sentinel: Option<&str>,
        quoted_marker_offsets: Option<HashSet<usize>>,
    ) -> Result<Option<usize>, Error> {
        let mut rendered = self.empty_copy()?;
        let mut decoded = String::new();
        let mut end = None;
        let (ids, offsets) = self.tokenize_rendered(text, sentinel)?;
        rendered.remember_quoted_markers(&offsets, 0, quoted_marker_offsets);
        for (position, id) in ids.into_iter().enumerate() {
            let token = rendered.resolve_token(id, true)?;
            decoded.push_str(&token.value);
            rendered.state.tokens.push(token.clone());
            rendered.push_prompt_token_to_parser(position)?;
            if let Some((group, close)) = Self::completed_boundary(&rendered.parser)
                && group == boundary.0
                && close.value == boundary.1
                && token.is_special
                && token.id == close.id
                && token.value == close.value
            {
                end = Some(decoded.len());
            }
        }
        let plain_text = match (sentinel, self.config.tokens.image_pad_token.as_deref()) {
            (Some(sentinel), Some(pad)) if text.contains(sentinel) => Cow::Owned(text.replace(sentinel, pad)),
            _ => Cow::Borrowed(text),
        };
        // A normalizing tokenizer or a template without the corresponding completed
        // message cannot supply a safe byte boundary for splicing.
        Ok(end
            .filter(|&plain_end| decoded == plain_text && plain_text[plain_end..].chars().all(char::is_whitespace))
            .map(|plain_end| text.len() - (plain_text.len() - plain_end)))
    }

    /// A closed root group, not merely a completed section inside an open message.
    fn completed_boundary(parser: &TokenStreamParser) -> Option<(&str, &token_stream_parser::types::Token)> {
        match parser.reduction().state().sections.last()? {
            ReductionParserSection::Group {
                name,
                close: Some(close),
                finished: true,
                ..
            } => Some((name, close)),
            _ => None,
        }
    }
}
