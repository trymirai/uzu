use shoji::{
    traits::backend::chat_token::{TokenClass, TokenLayout, TokenSpan},
    types::session::chat::{ChatContentBlock, ChatRole},
};
use token_stream_parser::{Parser as _, ParserState as _, reduction::ReductionParserSection};

use super::{Error, HanashiEncodingImpl, token::ToParserToken};

const REASONING_GROUP: &str = "reasoning";
const TOOL_RESULT_GROUP: &str = "tool_call_result";

impl HanashiEncodingImpl {
    /// Classes of the tokens encoded and decoded so far. A format whose messages carry no role has no classes.
    ///
    /// Classes are a hint: markup that a message quotes literally can end up in a wrong one.
    pub fn token_layout(&self) -> Result<TokenLayout, Error> {
        // Parse everything again, since the live parser may have dropped the history. Parser tokens carry their
        // position instead of their id, which parsing never looks at.
        let mut replay = self.empty_copy()?;
        let mut position = 0;
        while let Some(token) = self.state.tokens.get(position) {
            let mut parser_token = token.clone().to_parser_token();
            parser_token.id = position as u32;
            position += 1;
            if token.is_special && !self.framing_tokens.contains(&token.value) {
                continue;
            }
            if let Some((marker, length)) = self.sampled_marker(position - 1) {
                parser_token.value = marker;
                position += length - 1;
            }
            replay.parser.push_bulk(&parser_token)?;
        }
        let sections = &replay.parser.reduction().state().sections;

        // Templates may put tool results into a user turn, and so may a user who quotes the markup. Trust the
        // markup only when it accounts for exactly the results of the dialogue.
        let expected_results = self
            .state
            .messages
            .iter()
            .flat_map(|message| &message.content)
            .filter(|block| matches!(block, ChatContentBlock::ToolCallResult { .. }))
            .count();
        // Likewise, a message that quotes the frame of another one makes roles meaningless. A template puts tool results
        // either into frames of their own or into user ones.
        let mut assistant_frames = 0;
        let mut tool_frames = 0;
        let mut has_results_in_user_frames = false;
        for section in sections {
            match self.message_class(section, false) {
                Some(TokenClass::Answer) => assistant_frames += 1,
                Some(TokenClass::ToolResult) => tool_frames += 1,
                Some(TokenClass::User) => has_results_in_user_frames |= count_tool_results(section) > 0,
                _ => {},
            }
        }
        let messages = &self.state.messages;
        let assistant_messages =
            messages.iter().filter(|message| matches!(message.role, ChatRole::Assistant {})).count();
        let tool_messages = messages.iter().filter(|message| matches!(message.role, ChatRole::Tool {})).count();
        if assistant_frames > assistant_messages
            || tool_frames > tool_messages
            || (tool_frames > 0 && has_results_in_user_frames)
        {
            return Ok(TokenLayout {
                length: self.state.tokens.len(),
                spans: Vec::new(),
            });
        }
        let trusts_results = expected_results == sections.iter().map(count_tool_results).sum::<usize>();

        // The class changes at these positions.
        let mut changes: Vec<(u32, Option<TokenClass>)> = Vec::new();
        for section in sections {
            let class = match section {
                // Text between messages goes with the message before it.
                ReductionParserSection::Frame(_) => changes.last().and_then(|&(_, class)| class),
                ReductionParserSection::Group {
                    ..
                } => self.message_class(section, trusts_results),
            };
            push_classes(section, class, trusts_results, &mut changes);
        }
        let length = self.state.tokens.len();
        let ends = changes.iter().skip(1).map(|&(start, _)| start).chain(std::iter::once(length as u32));
        let mut spans: Vec<TokenSpan> = Vec::new();
        for (&(start, class), end) in changes.iter().zip(ends) {
            let Some(class) = class.filter(|_| start < end) else {
                continue;
            };
            match spans.last_mut() {
                Some(last) if last.class == class && last.range.end == start => last.range.end = end,
                _ => spans.push(TokenSpan {
                    range: start..end,
                    class,
                }),
            }
        }
        Ok(TokenLayout {
            length,
            spans,
        })
    }

    /// A marker that was sampled in several pieces from `position` on, with the number of pieces.
    fn sampled_marker(
        &self,
        position: usize,
    ) -> Option<(String, usize)> {
        let mut text = String::new();
        for (index, token) in self.state.tokens[position..].iter().enumerate() {
            if token.is_special || token.value.is_empty() {
                return None;
            }
            text.push_str(&token.value);
            if self.split_marker(&text)?.0 {
                return Some((text, index + 1));
            }
        }
        None
    }

    /// The class of what a message holds besides reasoning and tool results.
    fn message_class(
        &self,
        message: &ReductionParserSection,
        trusts_results: bool,
    ) -> Option<TokenClass> {
        let ReductionParserSection::Group {
            sections,
            ..
        } = message
        else {
            return None;
        };
        let role = sections.iter().find_map(|section| match section {
            ReductionParserSection::Group {
                name,
                ..
            } if name == "role" => Some(section.tokens().iter().map(|token| token.value.as_str()).collect::<String>()),
            _ => None,
        })?;
        match self.config.rendering.get_role_by_name(role.trim()) {
            ChatRole::Assistant {} => Some(TokenClass::Answer),
            ChatRole::Tool {} => Some(TokenClass::ToolResult),
            ChatRole::User {} if trusts_results && holds_only_tool_results(sections) => Some(TokenClass::ToolResult),
            ChatRole::User {} => Some(TokenClass::User),
            _ => None,
        }
    }
}

fn count_tool_results(section: &ReductionParserSection) -> usize {
    match section {
        ReductionParserSection::Group {
            name,
            ..
        } if name == TOOL_RESULT_GROUP => 1,
        ReductionParserSection::Group {
            sections,
            ..
        } => sections.iter().map(count_tool_results).sum(),
        ReductionParserSection::Frame(_) => 0,
    }
}

/// Whether nothing but whitespace surrounds the tool results of a message.
fn holds_only_tool_results(sections: &[ReductionParserSection]) -> bool {
    fn has_other_text(section: &ReductionParserSection) -> bool {
        match section {
            ReductionParserSection::Group {
                name,
                ..
            } if name == TOOL_RESULT_GROUP || name == "role" => false,
            ReductionParserSection::Group {
                sections,
                ..
            } => sections.iter().any(has_other_text),
            ReductionParserSection::Frame(_) => section.tokens().iter().any(|token| !token.value.trim().is_empty()),
        }
    }
    sections.iter().map(count_tool_results).sum::<usize>() > 0 && !sections.iter().any(has_other_text)
}

fn push_classes(
    section: &ReductionParserSection,
    class: Option<TokenClass>,
    trusts_results: bool,
    changes: &mut Vec<(u32, Option<TokenClass>)>,
) {
    let mut push = |position: u32, class| {
        if changes.last().is_none_or(|&(_, last)| last != class) {
            changes.push((position, class));
        }
    };
    match section {
        ReductionParserSection::Frame(_) => {
            if let Some(token) = section.tokens().first() {
                push(token.id, class);
            }
        },
        ReductionParserSection::Group {
            name,
            open,
            close,
            sections,
            ..
        } => {
            let class = match name.as_str() {
                REASONING_GROUP if class == Some(TokenClass::Answer) => Some(TokenClass::Reasoning),
                TOOL_RESULT_GROUP if class.is_some() && trusts_results => Some(TokenClass::ToolResult),
                _ => class,
            };
            if let Some(token) = open {
                push(token.id, class);
            }
            for section in sections {
                push_classes(section, class, trusts_results, changes);
            }
            if let Some(token) = close
                && changes.last().is_none_or(|&(_, last)| last != class)
            {
                changes.push((token.id, class));
            }
        },
    }
}
