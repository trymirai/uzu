use shoji::types::{
    basic::TokenId,
    session::chat::{ChatContentBlock, ChatMessage, ChatRole},
};
use token_stream_parser::{
    Parser as _,
    reduction::{ReductionParserGroup, ReductionParserSection},
    token_stream::TokenStreamParser,
};

use super::{Error, HanashiEncodingImpl, config::HanashiConfig};
use crate::Encoding as _;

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
        let Some(last) = self.state.tokens.last().cloned() else {
            return Ok(None);
        };
        let append_close = !last.is_special;
        let boundary = if has_preamble && append_close {
            // Only a new user turn may close a truncated plain-text reply. Tool
            // continuations and histories with multiple new messages keep the
            // conservative fallback path. The sampled reply must also be unchanged,
            // including edits that merely extend its text.
            if messages.len() != previous_len + 1
                || !matches!(messages.last().unwrap().role, ChatRole::User {})
                || messages[previous_len - 1] != self.state.messages[previous_len - 1]
            {
                return Ok(None);
            }
            let Some(boundary) = self.truncated_plain_text_boundary()? else {
                return Ok(None);
            };
            Some(boundary)
        } else if has_preamble && last.is_special {
            let Some((group, close)) = Self::completed_boundary(&self.parser) else {
                return Ok(None);
            };
            if last.id != close.id || last.value != close.value {
                return Ok(None);
            }
            Some((group.to_string(), close.value.clone()))
        } else if last.is_special && Some(last.id) == self.config.tokens.eos_token_id {
            None
        } else {
            return Ok(None);
        };
        let close = last.value.clone();
        let previous = self.fill_default_content(&self.state.messages)?;
        let mut previous_text = self.render_messages(&previous, false)?;
        let mut verified_prefix = false;
        if let Some(ref boundary) = boundary {
            let Some(prefix_end) = self.rendered_boundary(&previous_text, boundary)? else {
                return Ok(None);
            };
            let rendered_reply_end = prefix_end - boundary.1.len();
            verified_prefix = self.sampled_reply_matches_rendering(&previous_text[..rendered_reply_end], append_close);
            if append_close && !verified_prefix {
                return Ok(None);
            }
            // A completed reply already contains its closing marker; a
            // truncated reply must prefill that marker along with the suffix.
            let prefix_end = if append_close {
                prefix_end - boundary.1.len()
            } else {
                prefix_end
            };
            previous_text.truncate(prefix_end);
        } else if !previous_text.ends_with(&close) {
            return Ok(None);
        }

        let messages = self.fill_default_content(messages)?;
        let next_text = self.render_messages(&messages, true)?;
        let Some(suffix) = next_text.strip_prefix(&previous_text) else {
            return Ok(None);
        };

        let suffix_ids = self.tokenize(suffix)?;
        if suffix_ids.is_empty() {
            return Ok(None);
        }
        if append_close {
            let close = &boundary.as_ref().unwrap().1;
            if !suffix.starts_with(close) || suffix_ids.first().copied() != self.tokenizer.token_to_id(close) {
                return Ok(None);
            }
        }

        // Build the candidate separately: parsing/validation errors must not damage the
        // encoding that still describes the live backend. Replay the exact cached tokens.
        let mut candidate = self.empty_copy()?;
        if append_close {
            // The normal encoder isolates the new reply from literal markup in history.
            candidate.encode(messages)?;
            if candidate.state.text() != next_text {
                return Ok(None);
            }
        } else {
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
            if has_preamble {
                for token in &self.state.tokens {
                    candidate.push_token_to_parser(token, true)?;
                }
            } else {
                candidate.validator.validate_next(&ChatRole::Assistant {})?;
                candidate.state.messages.push(ChatMessage::assistant());
            }
        }
        candidate.state.tokens = self.state.tokens.clone();
        candidate.tokenizer_decode_ids = self.tokenizer_decode_ids.clone();
        candidate.tokenizer_decode_prefix = self.tokenizer_decode_prefix.clone();
        candidate.tokenizer_decode_prefix_index = self.tokenizer_decode_prefix_index;
        let mut decoded_suffix = String::new();
        for id in &suffix_ids {
            let token = match candidate.resolve_token(*id, true) {
                Ok(token) => token,
                Err(_) if append_close => return Ok(None),
                Err(error) => return Err(error),
            };
            decoded_suffix.push_str(&token.value);
            if has_preamble && !append_close {
                candidate.push_token_to_parser(&token, true)?;
            }
            candidate.state.tokens.push(token);
        }
        if append_close && decoded_suffix != suffix {
            return Ok(None);
        }
        candidate.parser.flush_extraction();
        candidate.update_messages_from_parser_state()?;
        candidate.continuation_prompt =
            (verified_prefix && decoded_suffix == suffix).then_some((next_text, candidate.state.tokens.len()));
        *self = candidate;

        Ok(Some(suffix_ids))
    }

    /// Verify the actual sampled span against the canonical input that created its cache.
    /// A completed fast path that cannot prove this relationship clears the snapshot.
    fn sampled_reply_matches_rendering(
        &self,
        rendered: &str,
        truncated: bool,
    ) -> bool {
        let Some((prompt, sampled_start)) = &self.continuation_prompt else {
            return false;
        };
        let Some(rendered_reply) = rendered.strip_prefix(prompt) else {
            return false;
        };
        let sampled_end = self.state.tokens.len() - usize::from(!truncated);
        let Some(sampled) = self.state.tokens.get(*sampled_start..sampled_end) else {
            return false;
        };
        let sampled_text: String = sampled.iter().map(|token| token.value.as_str()).collect();
        rendered_reply.trim() == sampled_text.trim()
    }

    /// Recognize an unclosed plain-text message without completing an open
    /// reasoning/tool section or consuming pending tokenizer/parser input.
    fn truncated_plain_text_boundary(&mut self) -> Result<Option<(String, String)>, Error> {
        if !self.pending_framing_tokens.is_empty()
            || self.state.tokens.last().is_none_or(|token| token.value.is_empty())
            || !self.state.messages.last().is_some_and(|message| {
                !message.content.is_empty()
                    && message.content.iter().all(|block| matches!(block, ChatContentBlock::Text { .. }))
            })
        {
            return Ok(None);
        }
        let Some(ReductionParserSection::Group {
            name,
            open: Some(open),
            close: None,
            finished: false,
            sections,
        }) = self.parser.reduction().state().sections.last()
        else {
            return Ok(None);
        };
        if Self::has_unfinished_nested_group(sections) {
            return Ok(None);
        }
        let Some(close) = self.config.parsing.reduction.groups.iter().find_map(|group| match group {
            ReductionParserGroup::Bounded {
                name: configured_name,
                open_token,
                close_tokens,
                ..
            } if configured_name == name && open_token == &open.value && close_tokens.len() == 1 => {
                close_tokens.first().cloned()
            },
            _ => None,
        }) else {
            return Ok(None);
        };
        let group = name.clone();
        let Some(id) = self.tokenizer.token_to_id(&close) else {
            return Ok(None);
        };
        let token = self.resolve_token(id, false)?;
        if !token.is_special || token.value != close {
            return Ok(None);
        }
        Ok(Some((group, close)))
    }

    fn has_unfinished_nested_group(sections: &[ReductionParserSection]) -> bool {
        sections.iter().any(|section| match section {
            ReductionParserSection::Group {
                open,
                finished,
                sections,
                ..
            } => (open.is_some() && !finished) || Self::has_unfinished_nested_group(sections),
            ReductionParserSection::Frame(_) => false,
        })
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
    ) -> Result<Option<usize>, Error> {
        let mut rendered = self.empty_copy()?;
        let mut decoded = String::new();
        let mut end = None;
        for id in self.tokenize(text)? {
            let token = rendered.resolve_token(id, true)?;
            decoded.push_str(&token.value);
            rendered.push_token_to_parser(&token, true)?;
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
        // A normalizing tokenizer or a template without the corresponding completed
        // message cannot supply a safe byte boundary for splicing.
        Ok(end.filter(|&end| decoded == text && text[end..].chars().all(char::is_whitespace)))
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
