use std::any::Any;

use iocraft::prelude::*;
use jiff::Zoned;
use nagare::{
    chat::{ChatSession, ChatSessionStreamChunk},
    tool::uzu_tool_function,
};
use shoji::types::{
    basic::{CancelToken, SamplingSeed, ToolCall},
    model::Model,
    session::chat::{ChatConfig, ChatContentBlock, ChatMessage, ChatReplyConfig, ChatReplyStats, ChatRole},
};
use uzu::engine::Engine;

use crate::{
    common::image,
    interactive::{
        components::{ApplicationState, HistoryCellType, TranscriptItem},
        helpers::HINT_SESSION_INTERRUPT,
        sessions::SessionState,
    },
};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ChatSessionStatus {
    Idle,
    Loading,
    Generating,
}

#[derive(Clone)]
pub struct ChatSessionState {
    session: Option<ChatSession>,
    pending_items: Vec<TranscriptItem>,
    pending_stats: Option<ChatReplyStats>,
    cancel_token: Option<CancelToken>,
    status: ChatSessionStatus,
}

impl ChatSessionState {
    pub fn loading() -> Self {
        Self {
            session: None,
            pending_items: Vec::new(),
            pending_stats: None,
            cancel_token: None,
            status: ChatSessionStatus::Loading,
        }
    }

    pub fn idle(session: ChatSession) -> Self {
        Self {
            session: Some(session),
            pending_items: Vec::new(),
            pending_stats: None,
            cancel_token: None,
            status: ChatSessionStatus::Idle,
        }
    }
}

impl SessionState for ChatSessionState {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }

    fn is_busy(&self) -> bool {
        matches!(self.status, ChatSessionStatus::Loading | ChatSessionStatus::Generating)
    }

    fn interrupt(&mut self) -> bool {
        let Some(cancel_token) = self.cancel_token.as_ref().filter(|cancel_token| !cancel_token.is_cancelled()) else {
            return false;
        };
        cancel_token.cancel();
        true
    }

    fn status_text(&self) -> Option<String> {
        let status = match self.status {
            ChatSessionStatus::Idle => "loaded".to_string(),
            ChatSessionStatus::Loading => "loading".to_string(),
            // The engine checks for a stop between tokens, so one asked for during prefill waits for the first token.
            ChatSessionStatus::Generating if self.cancel_token.as_ref().is_some_and(CancelToken::is_cancelled) => {
                "stopping".to_string()
            },
            ChatSessionStatus::Generating => format!("generating ({})", HINT_SESSION_INTERRUPT),
        };
        Some(status)
    }

    fn pending_history_cell(&self) -> Option<HistoryCellType> {
        if self.pending_items.is_empty() && self.pending_stats.is_none() {
            return None;
        }
        Some(HistoryCellType::ChatTranscript {
            items: self.pending_items.clone(),
            stats: self.pending_stats.clone(),
        })
    }
}

pub async fn ensure_session(
    state: State<ApplicationState>,
    model: &Model,
) -> Option<ChatSession> {
    let mut state = state;
    {
        let state = state.read();
        if let Some(session) = chat_state(&state).and_then(|chat_state| chat_state.session.clone()) {
            return Some(session);
        }
    }

    {
        let mut state = state.write();
        if let Some(model_state) = state.model_state.as_mut() {
            model_state.session_state = Some(Box::new(ChatSessionState::loading()));
        }
    }

    let (engine, seed, no_tools) = {
        let state = state.read();
        (state.engine.clone(), state.seed, state.no_tools)
    };
    let session = match create_session(&engine, model, seed, no_tools).await {
        Ok(session) => session,
        Err(error) => {
            let mut state = state.write();
            if let Some(model_state) = state.model_state.as_mut() {
                model_state.session_state = None;
            }
            state.history.push(HistoryCellType::CommandResult {
                result: format!("Failed to load session: {}", error),
            });
            return None;
        },
    };

    let sampling_defaults = session.sampling_defaults().await.unwrap_or_default();
    {
        let mut state = state.write();
        if let Some(model_state) = state.model_state.as_mut() {
            model_state.sampling_defaults = sampling_defaults;
            model_state.session_state = Some(Box::new(ChatSessionState::idle(session.clone())));
        }
    }
    Some(session)
}

pub async fn create_session(
    engine: &Engine,
    model: &Model,
    seed: Option<i64>,
    no_tools: bool,
) -> anyhow::Result<ChatSession> {
    let mut config = ChatConfig::default();
    if let Some(seed) = seed {
        config = config.with_sampling_seed(SamplingSeed::Custom {
            seed,
        });
    }
    let mut session = engine.chat(model.clone(), config).await?;
    if !no_tools && session.supports_tool_calls().await {
        session.add_tool(get_current_date_time).await?;
        session.add_tool(sleep).await?;
    }
    Ok(session)
}

/// A prompt split into its leading `@image` sources (file paths or URLs) and the text after them.
#[derive(Debug, PartialEq, Eq)]
struct UserPrompt {
    image_sources: Vec<String>,
    text: String,
}

fn parse_user_prompt(
    mut prompt: &str,
    accepts_images: bool,
) -> Result<UserPrompt, &'static str> {
    let mut image_sources = Vec::new();
    while prompt.starts_with("@image") {
        let end = prompt.find(['\r', '\n']).unwrap_or(prompt.len());
        let (line, rest) = prompt.split_at(end);
        let line = line.trim_end();
        if line == "@image" {
            return Err("Expected a path or URL after @image");
        }
        let Some(source) = line.strip_prefix("@image ") else {
            break;
        };
        if !accepts_images {
            return Err("This model does not accept images; @image needs a vision model");
        }

        let source = source.trim_start();
        let source = if let Some(path) = source.strip_prefix("~/") {
            let home = dirs::home_dir().ok_or("Cannot resolve ~/ because the home directory is unknown")?;
            home.join(path.trim_start_matches('/'))
                .into_os_string()
                .into_string()
                .map_err(|_| "Image path is not valid UTF-8")?
        } else {
            source.to_owned()
        };
        image_sources.push(source);

        let rest = rest.strip_prefix('\r').unwrap_or(rest);
        prompt = rest.strip_prefix('\n').unwrap_or(rest);
    }
    Ok(UserPrompt {
        image_sources,
        text: prompt.to_owned(),
    })
}

async fn load_user_message(prompt: UserPrompt) -> Result<ChatMessage, String> {
    let mut message = ChatMessage::user();
    for source in &prompt.image_sources {
        let bytes = load_image(source).await.map_err(|error| format!("Failed to load image {source}: {error}"))?;
        message.content.push(ChatContentBlock::Image {
            bytes,
        });
    }
    if !prompt.text.is_empty() || message.content.is_empty() {
        message.content.push(ChatContentBlock::Text {
            value: prompt.text,
        });
    }
    Ok(message)
}

async fn load_image(source: &str) -> Result<Vec<u8>, String> {
    if image::is_url(source) {
        image::load_url(source).await
    } else {
        tokio::fs::read(source).await.map_err(|error| error.to_string())
    }
}

pub async fn run_session(
    state: State<ApplicationState>,
    session: ChatSession,
    text: String,
) {
    let mut state = state;
    let (thinking_support, thinking_override, thinking, accepts_images) = {
        let state = state.read();
        (
            state.model_state.as_ref().map(|model_state| model_state.thinking).unwrap_or_default(),
            state.reasoning_effort_override(),
            state.thinking(),
            state.model_state.as_ref().is_some_and(|model_state| model_state.model.is_vision_capable()),
        )
    };

    let reasoning_effort = match thinking_override {
        Some(effort) => match thinking_support.fulfill_requested_effort(effort) {
            Ok(effort) => effort,
            Err(error) => {
                state.write().history.push(HistoryCellType::CommandResult {
                    result: format!("Invalid --reasoning-effort: {error}"),
                });
                return;
            },
        },
        None => thinking_support.with_preference(&thinking).reasoning_effort(),
    };

    {
        let mut state = state.write();
        let Some(chat_state) = chat_state_mut(&mut state) else {
            return;
        };
        if chat_state.is_busy() {
            return;
        }
        chat_state.status = ChatSessionStatus::Loading;
    }

    let mut messages = Vec::<ChatMessage>::new();
    if let Some(reasoning_effort) = reasoning_effort
        && session.messages().await.is_empty()
    {
        let system_message = ChatMessage::system().with_reasoning_effort(reasoning_effort);
        messages.push(system_message);
    };
    let message = match parse_user_prompt(&text, accepts_images) {
        Ok(prompt) => load_user_message(prompt).await,
        Err(error) => Err(error.to_owned()),
    };
    match message {
        Ok(message) => messages.push(message),
        Err(error) => {
            let mut state = state.write();
            if let Some(chat_state) = chat_state_mut(&mut state) {
                chat_state.status = ChatSessionStatus::Idle;
            }
            state.history.push(HistoryCellType::CommandResult {
                result: error,
            });
            return;
        },
    }

    let reply_config = ChatReplyConfig::default().with_sampling_policy(state.read().preferences().sampling.policy());
    {
        let mut state = state.write();
        if let Some(model_state) = state.model_state.as_mut() {
            model_state.thinking_locked = true;
        }
        if let Some(chat_state) = chat_state_mut(&mut state) {
            chat_state.pending_items = Vec::new();
            chat_state.pending_stats = None;
            chat_state.cancel_token = None;
            chat_state.status = ChatSessionStatus::Generating;
        }
    }

    let history_offset = session.messages().await.len();
    let stream = session.reply_with_stream(messages, reply_config).await;
    let mut latest_stats: Option<ChatReplyStats> = None;
    {
        let mut state = state.write();
        if let Some(chat_state) = chat_state_mut(&mut state) {
            chat_state.cancel_token = Some(stream.cancel_token());
        }
    }

    while let Some(chunk) = stream.next().await {
        match chunk {
            ChatSessionStreamChunk::Replies {
                replies,
            } => {
                if let Some(reply) = replies.last() {
                    latest_stats = Some(reply.stats.clone());
                }
            },
            ChatSessionStreamChunk::ToolResults {
                ..
            } => {},
            ChatSessionStreamChunk::Error {
                error,
            } => {
                state.write().history.push(HistoryCellType::CommandResult {
                    result: format!("Chat error: {}", error),
                });
                break;
            },
        }
        let items = build_transcript(&session.messages().await, history_offset);
        let mut state = state.write();
        if let Some(chat_state) = chat_state_mut(&mut state) {
            chat_state.pending_items = items;
            chat_state.pending_stats = latest_stats.clone();
        }
    }

    let final_items = build_transcript(&session.messages().await, history_offset);
    let mut state = state.write();
    if let Some(chat_state) = chat_state_mut(&mut state) {
        chat_state.pending_items = Vec::new();
        chat_state.pending_stats = None;
        chat_state.cancel_token = None;
        chat_state.status = ChatSessionStatus::Idle;
    }
    if !final_items.is_empty() || latest_stats.is_some() {
        state.history.push(HistoryCellType::ChatTranscript {
            items: final_items,
            stats: latest_stats,
        });
    }
}

/// A tool call is `calling` until its result message shows up in the history,
/// then it becomes `called`.
pub fn build_transcript(
    messages: &[ChatMessage],
    history_offset: usize,
) -> Vec<TranscriptItem> {
    let messages = &messages[history_offset.min(messages.len())..];
    let mut items = Vec::new();
    for (index, message) in messages.iter().enumerate() {
        if message.role != (ChatRole::Assistant {}) {
            continue;
        }
        if let Some(reasoning) =
            message.reasoning().map(|content| content.trim().to_string()).filter(|content| !content.is_empty())
        {
            items.push(TranscriptItem::Thinking(reasoning));
        }
        if let Some(text) = message.text().filter(|content| !content.is_empty()) {
            items.push(TranscriptItem::Text(text));
        }
        for tool_call in message.tool_calls() {
            items.push(TranscriptItem::ToolCall {
                name: tool_call.name.clone(),
                called: tool_call_called(messages, index, &tool_call),
            });
        }
    }
    items
}

fn tool_call_called(
    messages: &[ChatMessage],
    index: usize,
    tool_call: &ToolCall,
) -> bool {
    messages[index + 1..].iter().any(|message| {
        message.role == (ChatRole::Tool {})
            && message.tool_call_results().iter().any(|(identifier, _, _)| match (&tool_call.identifier, identifier) {
                (Some(call_identifier), Some(result_identifier)) => call_identifier == result_identifier,
                _ => true,
            })
    })
}

fn chat_state(state: &ApplicationState) -> Option<&ChatSessionState> {
    state
        .model_state
        .as_ref()
        .and_then(|model_state| model_state.session_state.as_deref())
        .and_then(|session_state| session_state.as_any().downcast_ref::<ChatSessionState>())
}

fn chat_state_mut(state: &mut ApplicationState) -> Option<&mut ChatSessionState> {
    state
        .model_state
        .as_mut()
        .and_then(|model_state| model_state.session_state.as_deref_mut())
        .and_then(|session_state| session_state.as_any_mut().downcast_mut::<ChatSessionState>())
}

/// Returns the current date and time in UTC and the device's local time, with explicit UTC offsets.
#[uzu_tool_function]
fn get_current_date_time() -> String {
    let now = Zoned::now();
    format!(
        "Current UTC date and time: {}.\nDevice local date and time: {}.",
        now.timestamp().strftime("%A, %-d %B %Y at %H:%M:%S (UTC%:z)"),
        now.strftime("%A, %-d %B %Y at %H:%M:%S (UTC%:z)"),
    )
}

/// Sleeps for the given number of seconds before responding, at most 60 seconds.
#[uzu_tool_function]
async fn sleep(
    /// Number of seconds to sleep, at most 60.
    seconds: f64
) -> Result<String, String> {
    if !(0.0..=60.0).contains(&seconds) {
        return Err(format!("Refusing to sleep for {} seconds, must be between 0 and 60", seconds));
    }
    tokio::time::sleep(std::time::Duration::from_secs_f64(seconds)).await;
    Ok(format!("Slept for {} seconds", seconds))
}

#[cfg(test)]
#[path = "../../../unit/interactive/chat_test.rs"]
mod tests;
