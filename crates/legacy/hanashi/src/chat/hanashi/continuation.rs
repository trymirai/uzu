mod frames;
#[cfg(test)]
#[path = "../../../unit/chat/hanashi/continuation.rs"]
mod tests;

use shoji::types::{
    basic::{Token, TokenId},
    session::chat::{ChatContentBlock, ChatMessage, ChatRole},
};
use token_stream_parser::{
    Parser as _, ParserState as _,
    reduction::{ReductionParserGroup as Group, ReductionParserSection as Section},
    token_stream::TokenStreamParser,
};

use super::{Completion, Error, HanashiEncodingImpl, config::HanashiConfig, token::ToParserToken};
use crate::chat::history;

#[derive(Clone, Copy)]
pub(super) struct FrameStart {
    pub byte: usize,
    pub token: usize,
    pub section: usize,
}

/// Canonical bytes and actual token indices are deliberately independent:
/// an earlier append can retain whitespace or a different BPE segmentation.
pub(super) struct PromptRecord {
    pub canonical: String,
    pub image_pad_offsets: Vec<usize>,
    pub sample_start: usize,
    pub input_messages: usize,
    pub opener: Option<FrameStart>,
}

impl HanashiEncodingImpl {
    /// Direct encoder callers can only infer a completed turn.
    pub fn try_append(
        &mut self,
        messages: &[ChatMessage],
    ) -> Result<Option<Vec<TokenId>>, Error> {
        self.try_append_after(messages, Completion::Stop)
    }

    /// The caller must have confirmed that the backend accepted every sampled ID.
    pub fn try_append_after(
        &mut self,
        messages: &[ChatMessage],
        reason: Completion,
    ) -> Result<Option<Vec<TokenId>>, Error> {
        if !self.eligible(messages, reason) {
            return Ok(None);
        }
        let (mut full, cut) = self.plan_append(messages, Some(reason))?;
        let Some(cut) = cut else {
            return Ok(None);
        };
        let ids = full.state.tokens[cut..].iter().map(|t| t.id).collect();
        self.commit_append(&mut full, cut);
        *self = full;
        Ok(Some(ids))
    }

    pub(in crate::chat) fn plan_append(
        &self,
        messages: &[ChatMessage],
        prior: Option<Completion>,
    ) -> Result<(Self, Option<usize>), Error> {
        let mut full = self.empty_copy()?;
        let previous = prior.filter(|&why| self.eligible(messages, why)).map(|why| (self, why));
        let cut = full.encode_prompt(messages, previous)?;
        let cut = cut.filter(|&cut| self.verify_suffix(&full, cut).unwrap_or(false));
        Ok((full, cut))
    }

    pub(in crate::chat) fn commit_append(
        &mut self,
        full: &mut Self,
        cut: usize,
    ) {
        let mut retained = std::mem::take(&mut self.state.tokens);
        retained.extend(full.state.tokens.drain(cut..));
        full.state.tokens = retained;
        if let Some(record) = &mut full.prompt {
            record.sample_start = full.state.tokens.len();
        }
    }

    fn empty_copy(&self) -> Result<Self, Error> {
        let copy = Self::new(
            HanashiConfig::Custom {
                config: self.config.clone(),
            },
            self.tokenizer.clone(),
        )?;
        #[cfg(test)]
        let copy = Self {
            full_encodings: self.full_encodings.clone(),
            ..copy
        };
        Ok(copy)
    }

    pub(super) fn restore_literals(
        &self,
        text: String,
        sentinel: Option<&str>,
    ) -> String {
        match (sentinel, self.config.tokens.image_pad_token.as_deref()) {
            (Some(escaped), Some(pad)) => text.replace(escaped, pad),
            _ => text,
        }
    }

    pub(in crate::chat) fn decoder_clean(&self) -> bool {
        self.decoder.ids.len() == self.decoder.prefix_index
            && self.pending_framing_tokens.is_empty()
            && !self.flushed_partial
    }

    fn eligible(
        &self,
        messages: &[ChatMessage],
        reason: Completion,
    ) -> bool {
        let Some(reply) = self.state.messages.last() else {
            return false;
        };
        if !self.decoder_clean()
            || messages.len() <= self.state.messages.len()
            || !matches!(reply.role, ChatRole::Assistant {})
            || reply.content.iter().any(|b| matches!(b, ChatContentBlock::ToolCallCandidate { .. }))
        {
            return false;
        }
        match reason {
            Completion::Stop => self.valid_stop(),
            Completion::Length => {
                self.prompt.as_ref().is_some_and(|p| p.opener.is_some())
                    && matches!(reply.content.as_slice(),
                        [ChatContentBlock::Text { value }] |
                        [ChatContentBlock::Reasoning { .. }, ChatContentBlock::Text { value }]
                        if !value.trim().is_empty())
            },
        }
    }

    /// Called during the one full encode, before isolating its generation frame.
    pub(super) fn find_cut(
        &self,
        full: &Self,
        reason: Completion,
        frames: &[FrameStart],
    ) -> Option<usize> {
        let new = full.prompt.as_ref()?;
        let cached = self.state.tokens.len();
        let old = self.prompt.as_ref();
        let reply = self.state.messages.last()?;
        let messages = &full.state.messages;
        let previous_len = self.state.messages.len();
        let last = self.state.tokens.last()?;
        let roots = &self.parser.reduction().state().sections;
        let shared = reason == Completion::Stop
            && roots.last().is_some_and(|s| frames::shared_call(s, last, &self.config.parsing.reduction.groups));
        if !history::compatible(&self.state.messages, messages, reason, shared) {
            return None;
        }

        let exact = || full.state.tokens.starts_with(&self.state.tokens);
        if let Some(p) = old {
            if p.input_messages + 1 != previous_len
                || p.sample_start >= cached
                || !new.canonical.starts_with(&p.canonical)
                || !new
                    .image_pad_offsets
                    .iter()
                    .copied()
                    .take_while(|&offset| offset < p.canonical.len())
                    .eq(p.image_pad_offsets.iter().copied())
            {
                return None;
            }
        } else if reason != Completion::Stop || !exact() {
            return None;
        }

        if self.config.rendering.jinja.preamble_control_key.is_none() {
            // The no-preamble sample was checked before rendering. Locate EOS
            // without replaying the prompt through Inkling's reply parser.
            if reason != Completion::Stop {
                return None;
            }
            let cut = full.cut_after_eos(&messages[..previous_len], last)?;
            return (old.is_some() || cut == cached).then_some(cut);
        }

        if let Some(p) = old
            && self.state.tokens[p.sample_start..]
                .iter()
                .any(|t| t.is_special && !self.framing_tokens.contains(&t.value))
        {
            return None;
        }
        let rendered = &full.parser.reduction().state().sections;
        let last_group = roots.last()?;
        if shared {
            if reply.tool_calls().is_empty() || !exact() {
                return None;
            }
            let start = frames.iter().rev().find(|f| f.token < cached)?;
            let counterpart = rendered.get(start.section)?;
            return frames::shared_result_matches(last_group, counterpart, last).then_some(cached);
        }

        let Some(record) = old else {
            // No canonical prompt was recorded. Only a literal token prefix
            // terminating at the same explicit outer close can re-establish it.
            let start = frames.iter().rev().find(|f| f.token < cached)?;
            let frame = rendered.get(start.section)?;
            return (frame == last_group
                && frames::closed_by(frame, last)
                && (!reply.tool_calls().is_empty() || full.is_next_turn(frames, cached, &messages[previous_len..]))
                && start.token + frame.tokens().len() == cached
                && frames::complete(frame, &self.config.parsing.reduction.groups))
            .then_some(cached);
        };

        self.framed_cut(full, frames, record, reason)
    }

    fn valid_stop(&self) -> bool {
        let Some((last, before)) = self.state.tokens.split_last() else {
            return false;
        };
        if !last.is_special {
            return false;
        }
        if self.config.rendering.jinja.preamble_control_key.is_some() {
            // Framed stops are checked against the canonical close in find_cut.
            return true;
        }
        Some(last.id) == self.config.tokens.eos_token_id
            && self.prompt.as_ref().is_none_or(|p| {
                before.get(p.sample_start..).is_some_and(|sampled| self.valid_sample_before_eos(sampled))
            })
    }

    // Without a preamble, the reply parser ignores role markers and EOS.
    // Permit the configured assistant marker only before a content group.
    // In particular a sampled pad must never introduce an unbacked image.
    fn valid_sample_before_eos(
        &self,
        sampled: &[Token],
    ) -> bool {
        let mut header = false;
        let mut inside: Option<&[String]> = None;
        let pad = self.image_pad_token_id();
        for (index, token) in sampled.iter().enumerate() {
            if Some(token.id) == pad || Some(token.id) == self.config.tokens.eos_token_id {
                return false;
            }
            if !token.is_special {
                continue;
            }
            if let Some(closes) = inside.take() {
                if !closes.contains(&token.value) {
                    return false;
                }
            } else if self.config.tokens.assistant_message_token.as_ref() == Some(&token.value) {
                if header || (index > 0 && !sampled[index - 1].is_special) {
                    return false;
                }
                header = true;
            } else {
                let Some(closes) = self.config.parsing.reduction.groups.iter().find_map(|g| match g {
                    Group::Bounded {
                        open_token,
                        close_tokens,
                        ..
                    } if *open_token == token.value => Some(close_tokens),
                    _ => None,
                }) else {
                    return false;
                };
                header = false;
                inside = Some(closes);
            }
        }
        !header && inside.is_none()
    }

    fn cut_after_eos(
        &self,
        previous: &[ChatMessage],
        eos: &Token,
    ) -> Option<usize> {
        let (text, sentinel) = self.render_messages(previous, false).ok()?;
        let text = self.restore_literals(text, sentinel.as_deref());
        if !text.ends_with(&eos.value) || !self.prompt.as_ref()?.canonical.starts_with(&text) {
            return None;
        }
        let mut bytes = 0;
        let index = self.state.tokens.iter().position(|token| {
            bytes += token.value.len();
            bytes == text.len() && token == eos
        })?;
        Some(index + 1)
    }

    fn framed_cut(
        &self,
        full: &Self,
        frames: &[FrameStart],
        record: &PromptRecord,
        reason: Completion,
    ) -> Option<usize> {
        let old_start = record.opener?;
        let start = frames.iter().find(|f| f.byte == old_start.byte)?;
        let live = self.parser.reduction().state().sections.get(old_start.section..)?;
        let rendered = &full.parser.reduction().state().sections;
        let canonical = rendered.get(start.section..start.section.checked_add(live.len())?)?;
        let Section::Group {
            close: Some(close),
            finished: true,
            ..
        } = canonical.last()?
        else {
            return None;
        };
        if !close.is_special {
            return None;
        }
        let mut index = start.token;
        for token in canonical.iter().flat_map(|section| section.tokens()) {
            if !matches_token(full.state.tokens.get(index)?, token) {
                return None;
            }
            index += 1;
        }
        let close_index = index.checked_sub(1)?;
        let marker = full.state.tokens.get(close_index)?;
        if !matches_token(marker, close) {
            return None;
        }

        // Hidden specials are not represented in the reduction tree. Account
        // for the whole sampled span, including the bytes after the preamble.
        let sampled = &self.state.tokens[record.sample_start..];
        let active = live.iter().flat_map(|s| s.tokens()).map(|t| t.value.as_str()).collect::<String>();
        let body = active.strip_prefix(record.canonical.get(old_start.byte..)?)?;
        if !body.bytes().eq(sampled.iter().flat_map(|t| t.value.bytes())) {
            return None;
        }

        let cut = match reason {
            Completion::Stop if marker == self.state.tokens.last()? && frames::closed_by(live.last()?, marker) => index,
            Completion::Length if self.can_close(live, marker) => close_index,
            _ => return None,
        };
        let reply = self.state.messages.last()?;
        if !frames::equivalent(live, canonical, reply, &self.config, reason, sampled) {
            return None;
        }
        if reply.tool_calls().is_empty()
            && !full.is_next_turn(frames, index, &full.state.messages[self.state.messages.len()..])
        {
            return None;
        }
        Some(cut)
    }

    fn is_next_turn(
        &self,
        frames: &[FrameStart],
        after: usize,
        added: &[ChatMessage],
    ) -> bool {
        let Some((reply, inputs)) = frames[frames.partition_point(|f| f.token < after)..].split_last() else {
            return false;
        };
        let sections = &self.parser.reduction().state().sections;
        let roles = &self.config.rendering.rendering;
        let role_matches = |frame: &FrameStart, role: &ChatRole| {
            roles.get(role).is_some_and(|cfg| frames::role(&sections[frame.section]).as_deref() == Some(&cfg.role))
        };
        // Each newly supplied message must explain one complete frame. An
        // extra close outside a group can otherwise be invisible to the parser.
        if inputs.len() != added.len() || !inputs.first().is_some_and(|f| self.only_separator(after, f.token)) {
            return false;
        }
        for (frame, message) in inputs.iter().zip(added) {
            let section = &sections[frame.section];
            if !role_matches(frame, &message.role)
                || !matches!(
                    section,
                    Section::Group {
                        finished: true,
                        close: Some(_),
                        ..
                    }
                )
            {
                return false;
            }
        }
        role_matches(reply, &ChatRole::Assistant {})
            && matches!(
                &sections[reply.section],
                Section::Group {
                    finished: false,
                    close: None,
                    ..
                }
            )
    }

    fn only_separator(
        &self,
        start: usize,
        end: usize,
    ) -> bool {
        self.state
            .tokens
            .get(start..end)
            .is_some_and(|tokens| tokens.iter().all(|t| !t.is_special && t.value.trim().is_empty()))
    }

    fn can_close(
        &self,
        live: &[Section],
        marker: &Token,
    ) -> bool {
        let Some(Section::Group {
            close: None,
            finished: false,
            ..
        }) = live.last()
        else {
            return false;
        };
        let Ok(mut trial) = TokenStreamParser::new(self.config.parsing.clone()) else {
            return false;
        };
        if self.state.messages.iter().any(|m| !m.tool_namespaces().is_empty()) {
            trial.set_variable("tools", true.into());
        }
        for token in live.iter().flat_map(|s| s.tokens()) {
            if trial.push_bulk(token).is_err() {
                return false;
            }
        }
        if trial.reduction().state().sections != live || trial.push_bulk(&marker.clone().to_parser_token()).is_err() {
            return false;
        }
        let sections = &trial.reduction().state().sections;
        sections.len() == live.len() && sections.last().is_some_and(|s| frames::closed_by(s, marker))
    }

    fn verify_suffix(
        &self,
        full: &Self,
        cut: usize,
    ) -> Result<bool, Error> {
        let Some(record) = full.prompt.as_ref() else {
            return Ok(false);
        };
        let suffix = &full.state.tokens[cut..];
        if suffix.is_empty() || !full.decoder_clean() {
            return Ok(false);
        }
        let pad = self.image_pad_token_id();
        let mut trial = self.decoder.clone();
        let Some(mut offset) = record.canonical.len().checked_sub(suffix.iter().map(|t| t.value.len()).sum::<usize>())
        else {
            return Ok(false);
        };
        let cached_pads = record.image_pad_offsets.partition_point(|&b| b < offset);
        let retained_pads = self.prompt.as_ref().map_or_else(
            || self.state.tokens.iter().filter(|t| Some(t.id) == pad).count(),
            |p| p.image_pad_offsets.len(),
        );
        if retained_pads != cached_pads {
            return Ok(false);
        }
        let mut pads = record.image_pad_offsets[cached_pads..].iter();
        for expected in suffix {
            let token = trial.resolve(&self.tokenizer, expected.id)?;
            if &token != expected || (Some(token.id) == pad && pads.next() != Some(&offset)) {
                return Ok(false);
            }
            offset += token.value.len();
        }
        Ok(pads.next().is_none() && trial == full.decoder)
    }
}

fn matches_token(
    token: &Token,
    parser: &token_stream_parser::types::Token,
) -> bool {
    token.id == parser.id && token.value == parser.value && token.is_special == parser.is_special
}
