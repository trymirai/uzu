use serde::{Deserialize, Serialize};
use shoji::types::{
    basic::{ReasoningEffort, ToolCall},
    session::chat::{ChatContentBlock, ChatMessage, ChatReply, ChatReplyFinishReason, ChatRole},
};

use crate::{chart::ChartSpec, events::ParsedTextSnapshot};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RunStatsSection {
    pub duration: f64,
    pub tokens_count: u32,
    pub tokens_per_second: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TotalStats {
    pub duration: f64,
    pub tokens_count_input: u32,
    pub tokens_count_output: u32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SessionOutputStats {
    pub prefill_stats: RunStatsSection,
    pub generate_stats: RunStatsSection,
    pub total_stats: TotalStats,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tokens_per_forward_pass: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "camelCase", rename_all_fields = "camelCase")]
pub enum TranscriptItem {
    Thinking {
        text: String,
        #[serde(default)]
        completed: bool,
    },
    Text {
        text: String,
    },
    Chart {
        chart: ChartSpec,
    },
    ToolCall {
        name: String,
        called: bool,
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        failed: bool,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ChatInputMessage {
    pub role: ChatRole,
    pub content: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
}

pub fn sanitize_model_text(s: &str) -> String {
    s.chars()
        .filter(|&c| {
            !((c.is_control() && c != '\n' && c != '\r' && c != '\t')
                || c == '\u{FFFD}'
                || c == '\u{FFFC}'
                || c == '\u{FEFF}')
        })
        .collect()
}

pub fn build_chat_message(msg: &ChatInputMessage) -> ChatMessage {
    match msg.role {
        ChatRole::System {} => ChatMessage::system().with_text(msg.content.clone()),
        ChatRole::User {} => ChatMessage::user().with_text(msg.content.clone()),
        _ => {
            let mut assistant = ChatMessage::assistant();
            if let Some(reasoning) = msg.reasoning_content.as_deref().filter(|v| !v.is_empty()) {
                assistant = assistant.with_reasoning(reasoning.to_string());
            }
            assistant.with_text(msg.content.clone())
        },
    }
}

pub fn build_history_prefix(
    raw: &[ChatInputMessage],
    reasoning_effort: Option<ReasoningEffort>,
    system_extra_instruction: Option<&str>,
) -> Vec<ChatMessage> {
    let mut messages: Vec<ChatMessage> = raw.iter().map(build_chat_message).collect();
    if let Some(instruction) = system_extra_instruction.filter(|s| !s.trim().is_empty()) {
        if let Some(sys) = messages.iter_mut().find(|m| m.role == (ChatRole::System {})) {
            *sys = sys.with_text(format!("\n\n{instruction}"));
        } else {
            messages.insert(0, ChatMessage::system().with_text(instruction.to_string()));
        }
    }
    if let Some(effort) = reasoning_effort {
        if let Some(index) = messages.iter().position(|m| m.role == (ChatRole::System {})) {
            messages[index] = messages[index].with_reasoning_effort(effort);
        } else {
            messages.insert(0, ChatMessage::system().with_reasoning_effort(effort));
        }
    }
    messages
}

pub fn map_reply_stats(reply: Option<&ChatReply>) -> SessionOutputStats {
    let stats = reply.map(|r| &r.stats);
    let prefill_duration = stats.and_then(|s| s.time_to_first_token).unwrap_or(0.0);
    let total_duration = stats.map(|s| s.duration).unwrap_or(0.0);
    let generate_duration = (total_duration - prefill_duration).max(0.0);
    let input_tokens = stats.and_then(|s| s.tokens_count_input).unwrap_or(0);
    let output_tokens = stats.and_then(|s| s.tokens_count_output).unwrap_or(0);
    SessionOutputStats {
        prefill_stats: RunStatsSection {
            duration: prefill_duration,
            tokens_count: input_tokens,
            tokens_per_second: stats.and_then(|s| s.prefill_tokens_per_second).unwrap_or(0.0),
        },
        generate_stats: RunStatsSection {
            duration: generate_duration,
            tokens_count: output_tokens,
            tokens_per_second: stats.and_then(|s| s.generate_tokens_per_second).unwrap_or(0.0),
        },
        total_stats: TotalStats {
            duration: total_duration,
            tokens_count_input: input_tokens,
            tokens_count_output: output_tokens,
        },
        tokens_per_forward_pass: stats.and_then(|s| s.speculator_stats.as_ref()).map(|s| s.tokens_per_forward_pass),
    }
}

pub fn parsed_from(
    text: &str,
    reasoning: &str,
) -> Option<ParsedTextSnapshot> {
    let chain = reasoning.trim();
    let resp = text.trim();
    if chain.is_empty() && resp.is_empty() {
        return None;
    }
    Some(ParsedTextSnapshot {
        chain_of_thought: (!chain.is_empty()).then(|| sanitize_model_text(chain)),
        response: (!resp.is_empty()).then(|| sanitize_model_text(resp)),
    })
}

#[derive(Default)]
pub struct ReplyTextAccumulator {
    completed_text: String,
    completed_reasoning: String,
    pub text: String,
    pub reasoning: String,
    tool_turn_finished: bool,
}

impl ReplyTextAccumulator {
    pub fn update(
        &mut self,
        reply: &ChatReply,
    ) {
        if self.tool_turn_finished {
            self.completed_text = join_turns(&self.completed_text, &self.text);
            self.completed_reasoning = join_turns(&self.completed_reasoning, &self.reasoning);
        }
        self.text = reply.message.text().unwrap_or_default();
        self.reasoning = reply.message.reasoning().unwrap_or_default();
        self.tool_turn_finished = reply.finish_reason == Some(ChatReplyFinishReason::ToolCalls);
    }

    pub fn raw(&self) -> (String, String) {
        (join_turns(&self.completed_text, &self.text), join_turns(&self.completed_reasoning, &self.reasoning))
    }

    pub fn effective(
        &self,
        promote_reasoning: bool,
    ) -> (String, String) {
        if promote_reasoning {
            (join_turns(&self.completed_text, &self.reasoning), self.completed_reasoning.clone())
        } else {
            self.raw()
        }
    }
}

fn join_turns(
    first: &str,
    second: &str,
) -> String {
    match (first.is_empty(), second.is_empty()) {
        (true, _) => second.to_string(),
        (_, true) => first.to_string(),
        _ => format!("{first}\n\n{second}"),
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum TranscriptUpdate {
    Snapshot(Vec<TranscriptItem>),
    Delta {
        index: usize,
        delta: String,
    },
}

#[derive(Default)]
pub struct TranscriptBuilder {
    messages: Vec<ChatMessage>,
    finish_reason: Option<ChatReplyFinishReason>,
    promote_reasoning: bool,
    stream_snapshot_valid: bool,
    last_item_index: Option<usize>,
    reply_dirty: bool,
}

impl TranscriptBuilder {
    pub fn stream_update(
        &mut self,
        previous: Option<&ChatReply>,
        reply: &ChatReply,
        promote_reasoning: bool,
    ) -> Option<TranscriptUpdate> {
        if self.stream_snapshot_valid
            && self.promote_reasoning == promote_reasoning
            && reply.finish_reason.is_none()
            && let Some(previous) = previous.filter(|p| p.finish_reason.is_none())
            && let Some(delta) = visible_delta(&previous.message, &reply.message, promote_reasoning)
            && (delta.is_empty() || self.last_item_index.is_some())
        {
            self.reply_dirty = true;
            return (!delta.is_empty()).then(|| TranscriptUpdate::Delta {
                index: self.last_item_index.expect("visible item"),
                delta,
            });
        }

        self.update(reply);
        self.promote_reasoning = promote_reasoning;
        let items = self.items(false);
        self.last_item_index = items.len().checked_sub(1);
        self.stream_snapshot_valid = true;
        Some(TranscriptUpdate::Snapshot(items))
    }

    pub fn flush_reply(
        &mut self,
        reply: Option<&ChatReply>,
    ) {
        if self.reply_dirty
            && let Some(reply) = reply
        {
            self.update(reply);
        }
    }

    pub fn update(
        &mut self,
        reply: &ChatReply,
    ) {
        if self.finish_reason.is_some() || self.messages.is_empty() {
            self.messages.push(reply.message.clone());
        } else if let Some(last) = self.messages.last_mut() {
            *last = reply.message.clone();
        }
        self.finish_reason = reply.finish_reason.clone();
        self.reply_dirty = false;
        self.stream_snapshot_valid = false;
    }

    pub fn tool_results(
        &mut self,
        messages: Vec<ChatMessage>,
    ) {
        self.messages.extend(messages);
        self.finish_reason = Some(ChatReplyFinishReason::ToolCalls);
        self.stream_snapshot_valid = false;
    }

    pub fn set_reasoning_promotion(
        &mut self,
        enabled: bool,
    ) {
        if self.promote_reasoning != enabled {
            self.promote_reasoning = enabled;
            self.stream_snapshot_valid = false;
        }
    }

    pub fn items(
        &self,
        finished: bool,
    ) -> Vec<TranscriptItem> {
        let last_assistant = self.messages.iter().rposition(|message| message.role == (ChatRole::Assistant {}));
        let mut items = Vec::new();
        let mut pending: Vec<(&ToolCall, Option<usize>)> = Vec::new();

        for (message_index, message) in self.messages.iter().enumerate() {
            if message.role == (ChatRole::Assistant {}) {
                let last = Some(message_index) == last_assistant;
                for block in &message.content {
                    match block {
                        ChatContentBlock::Reasoning {
                            value,
                        } if !value.trim().is_empty() => {
                            if last && self.promote_reasoning {
                                complete_thinking(&mut items);
                                items.push(TranscriptItem::Text {
                                    text: sanitize_model_text(value),
                                });
                            } else {
                                let text = sanitize_model_text(value.trim());
                                if let Some(TranscriptItem::Thinking {
                                    text: previous,
                                    ..
                                }) = items.last_mut()
                                {
                                    previous.push_str("\n\n");
                                    previous.push_str(&text);
                                } else {
                                    items.push(TranscriptItem::Thinking {
                                        text,
                                        completed: false,
                                    });
                                }
                            }
                        },
                        ChatContentBlock::Text {
                            value,
                        } if !value.trim().is_empty() => {
                            complete_thinking(&mut items);
                            items.push(TranscriptItem::Text {
                                text: sanitize_model_text(value),
                            });
                        },
                        ChatContentBlock::ToolCall {
                            value,
                        } => {
                            let item_index = if hidden_call(value) {
                                None
                            } else {
                                complete_thinking(&mut items);
                                let index = items.len();
                                items.push(TranscriptItem::ToolCall {
                                    name: value.name.clone(),
                                    called: false,
                                    failed: false,
                                });
                                Some(index)
                            };
                            pending.push((value, item_index));
                        },
                        _ => {},
                    }
                }
            } else if message.role == (ChatRole::Tool {}) {
                for block in &message.content {
                    let ChatContentBlock::ToolCallResult {
                        identifier,
                        name,
                        value,
                    } = block
                    else {
                        continue;
                    };
                    let exact = identifier
                        .as_ref()
                        .and_then(|id| pending.iter().position(|(call, _)| call.identifier.as_ref() == Some(id)));
                    let matched = exact.or_else(|| {
                        let name = name.as_ref()?;
                        pending.iter().position(|(call, _)| {
                            (identifier.is_none() || call.identifier.is_none()) && &call.name == name
                        })
                    });
                    if let Some(index) = matched {
                        let (call, item_index) = pending.remove(index);
                        if let Some(item_idx) = item_index {
                            let result = serde_json::from_str::<serde_json::Value>(&value.json).ok();
                            let failed = result.as_ref().is_some_and(|v| v.get("error").is_some());
                            let chart = if call.name == "show_chart" && !failed {
                                result
                                    .and_then(|v| serde_json::from_value::<ChartSpec>(v).ok())
                                    .filter(|chart| chart.validate().is_ok())
                            } else {
                                None
                            };
                            items[item_idx] = match chart {
                                Some(chart) => TranscriptItem::Chart {
                                    chart,
                                },
                                None => TranscriptItem::ToolCall {
                                    name: call.name.clone(),
                                    called: true,
                                    failed: failed || call.name == "show_chart",
                                },
                            };
                        }
                    }
                }
            }
        }

        if finished || self.finish_reason.as_ref().is_some_and(|reason| *reason != ChatReplyFinishReason::ToolCalls) {
            complete_thinking(&mut items);
        }
        items
    }
}

fn hidden_call(call: &ToolCall) -> bool {
    call.name == "set_chat_name"
}

fn complete_thinking(items: &mut [TranscriptItem]) {
    if let Some(TranscriptItem::Thinking {
        completed,
        ..
    }) = items.last_mut()
    {
        *completed = true;
    }
}

fn visible_delta(
    previous: &ChatMessage,
    current: &ChatMessage,
    promote_reasoning: bool,
) -> Option<String> {
    if previous.role != (ChatRole::Assistant {})
        || current.role != previous.role
        || current.metadata != previous.metadata
    {
        return None;
    }
    let visible = |block: &&ChatContentBlock| match block {
        ChatContentBlock::Reasoning {
            value,
        }
        | ChatContentBlock::Text {
            value,
        } => !value.trim().is_empty(),
        ChatContentBlock::ToolCall {
            value,
        } => !hidden_call(value),
        _ => false,
    };
    let mut prev_blocks = previous.content.iter().filter(visible);
    let mut curr_blocks = current.content.iter().filter(visible);

    loop {
        match (prev_blocks.next(), curr_blocks.next()) {
            (Some(p), Some(c)) if p == c => continue,
            (None, None) => return Some(String::new()),
            (Some(p), Some(c)) => {
                if prev_blocks.next().is_some() || curr_blocks.next().is_some() {
                    return None;
                }
                return match (p, c) {
                    (
                        ChatContentBlock::Text {
                            value: prev,
                        },
                        ChatContentBlock::Text {
                            value: curr,
                        },
                    ) => suffix_delta(prev, curr, false),
                    (
                        ChatContentBlock::Reasoning {
                            value: prev,
                        },
                        ChatContentBlock::Reasoning {
                            value: curr,
                        },
                    ) => suffix_delta(prev, curr, !promote_reasoning),
                    _ => None,
                };
            },
            _ => return None,
        }
    }
}

fn suffix_delta(
    previous: &str,
    current: &str,
    trimmed: bool,
) -> Option<String> {
    let prev = sanitize_model_text(if trimmed {
        previous.trim()
    } else {
        previous
    });
    let curr = sanitize_model_text(if trimmed {
        current.trim()
    } else {
        current
    });
    curr.strip_prefix(&prev).map(str::to_string)
}
