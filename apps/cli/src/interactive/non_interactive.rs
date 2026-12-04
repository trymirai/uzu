use std::io::{self, IsTerminal, Write};

use anyhow::{Context, Result, bail};
use iocraft::prelude::*;
use nagare::chat::ChatSessionStreamChunk;
use shoji::types::{
    basic::{Grammar, ReasoningEffort},
    session::chat::{ChatMessage, ChatReplyConfig},
};
use uzu::{
    engine::{Engine, EngineConfig},
    storage::DownloadPhase,
};

use crate::{
    common::{
        cli_helpers::{load_default_model_identifier, load_global_instructions},
        thinking::ThinkingSupport,
    },
    interactive::{
        components::{ApplicationState, TranscriptItem, chat_transcript_component, sampling_policy_with_temperature},
        sessions::chat::{build_transcript, create_session},
    },
};

pub struct NonInteractiveOptions {
    pub model: Option<String>,
    pub prompt: String,
    pub instructions: Option<String>,
    pub temperature: Option<f64>,
    pub reasoning_effort: Option<ReasoningEffort>,
    pub seed: Option<i64>,
    pub grammar: Option<Grammar>,
    pub token_limit: Option<u32>,
}

pub async fn run_non_interactive(options: NonInteractiveOptions) -> Result<()> {
    let preferences = ApplicationState::load_preferences().unwrap_or_default();
    let model_id = options
        .model
        .or_else(load_default_model_identifier)
        .or_else(|| preferences.selected_model_id.clone())
        .context("No model specified and no default model configured (pass --model or run /model)")?;

    let config = EngineConfig::from_env();
    let engine = Engine::new(config).await?;
    let model =
        engine.resolve_model(model_id.clone()).await?.with_context(|| format!("Model not found: {model_id}"))?;
    if !model.is_chat_capable() {
        bail!("one-shot prompt requires a chat model");
    }

    if model.is_downloadable() {
        let download = engine.download(&model).await?;
        let mut announced = false;
        while let Some(update) = download.next().await {
            if !announced && update.is_in_progress() {
                eprintln!("Downloading {}", model.identifier);
                announced = true;
            }
        }
        match engine.download_state(&model).await.map(|state| state.phase) {
            Some(DownloadPhase::Downloaded {}) => {},
            Some(DownloadPhase::Error {
                message,
            }) => bail!("Model download failed: {}: {message}", model.identifier),
            _ => bail!("Model download did not complete: {}", model.identifier),
        }
    }

    let support = ThinkingSupport::for_model(&model);
    let effort = match options.reasoning_effort {
        Some(effort) => support
            .fulfill_requested_effort(effort)
            .map_err(|error| anyhow::anyhow!("Invalid --reasoning-effort: {error}"))?,
        None => support.with_preference(&preferences.thinking).reasoning_effort(),
    };
    let instructions = options.instructions.or_else(load_global_instructions);
    let session = create_session(&engine, &model, options.seed, true).await?;
    let mut messages = Vec::new();
    if effort.is_some() || instructions.as_deref().is_some_and(|s| !s.trim().is_empty()) {
        let mut system_message = ChatMessage::system();
        if let Some(effort) = effort {
            system_message = system_message.with_reasoning_effort(effort);
        }
        if let Some(prompt) = instructions.filter(|s| !s.trim().is_empty()) {
            system_message = system_message.with_text(prompt);
        }
        messages.push(system_message);
    }
    messages.push(ChatMessage::user().with_text(options.prompt));

    let reply_config = ChatReplyConfig::default()
        .with_sampling_policy(sampling_policy_with_temperature(&preferences.sampling, options.temperature))
        .with_grammar(options.grammar)
        .with_token_limit(options.token_limit);
    let stream = session.reply_with_stream(messages, reply_config).await;
    let cancel_token = stream.cancel_token();
    let theme = preferences.theme;
    let piped_stdout = !io::stdout().is_terminal();

    let result = async move {
        let mut stdout = io::stdout();
        let mut plain = PlainTranscript::default();
        let mut stats = None;
        while let Some(chunk) = stream.next().await {
            match chunk {
                ChatSessionStreamChunk::Replies {
                    replies,
                } => {
                    if let Some(reply) = replies.last() {
                        stats = Some(reply.stats.clone());
                    }
                },
                ChatSessionStreamChunk::ToolResults {
                    ..
                } => {},
                ChatSessionStreamChunk::Error {
                    error,
                } => return Err(error.into()),
            }
            let items = build_transcript(&session.messages().await, 0);
            if piped_stdout {
                plain.write_text_only(&mut stdout, items, false)?;
            } else {
                plain.write(&mut stdout, items, false)?;
            }
        }

        let stats = stats.context("No response generated")?;
        let items = build_transcript(&session.messages().await, 0);
        if piped_stdout {
            plain.write_text_only(&mut stdout, items, true)?;
            writeln!(stdout)?;
        } else {
            plain.write(&mut stdout, items, true)?;
            writeln!(stdout)?;
            chat_transcript_component(
                Vec::new(),
                Some(stats),
                theme.subtitle_color,
                theme.overlay_color(),
                theme.padding(),
                false,
            )
            .write(&mut stdout)?;
        }
        stdout.flush()?;
        Ok(())
    }
    .await;
    cancel_token.cancel();
    result
}

#[derive(Default)]
struct PlainTranscript {
    reasoning: String,
    text: String,
    last_was_thinking: Option<bool>,
}

impl PlainTranscript {
    fn write_text_only(
        &mut self,
        output: &mut impl Write,
        items: Vec<TranscriptItem>,
        finished: bool,
    ) -> io::Result<()> {
        let mut text = String::new();
        for item in items {
            if let TranscriptItem::Text(value) = item {
                text.push_str(&value);
            }
        }
        self.write_part(output, &text, false, finished)?;
        output.flush()
    }

    fn write(
        &mut self,
        output: &mut impl Write,
        items: Vec<TranscriptItem>,
        finished: bool,
    ) -> io::Result<()> {
        let mut reasoning = String::new();
        let mut text = String::new();
        for item in items {
            match item {
                TranscriptItem::Thinking(value) => reasoning.push_str(&value),
                TranscriptItem::Text(value) => text.push_str(&value),
                TranscriptItem::ToolCall {
                    ..
                } => {},
            }
        }
        if self.last_was_thinking == Some(false)
            && reasoning.trim_end_matches(|ch: char| ch == '\u{fffd}' || ch.is_whitespace()).len()
                > self.reasoning.len()
        {
            self.write_part(output, &text, false, true)?;
        }
        self.write_part(output, &reasoning, true, finished)?;
        if self.last_was_thinking == Some(true) && text.trim_end_matches('\u{fffd}').len() > self.text.len() {
            self.write_part(output, &reasoning, true, true)?;
        }
        self.write_part(output, &text, false, finished)?;
        output.flush()
    }

    fn write_part(
        &mut self,
        output: &mut impl Write,
        text: &str,
        is_thinking: bool,
        finished: bool,
    ) -> io::Result<()> {
        let previous = if is_thinking {
            &mut self.reasoning
        } else {
            &mut self.text
        };
        let delta = text.strip_prefix(previous.as_str()).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, "Model output changed text that was already written")
        })?;
        let delta = if finished {
            delta
        } else {
            delta.trim_end_matches(|ch: char| ch == '\u{fffd}' || (is_thinking && ch.is_whitespace()))
        };
        if delta.is_empty() {
            return Ok(());
        }
        if self.last_was_thinking.is_some_and(|last| last != is_thinking) {
            writeln!(output)?;
        }
        output.write_all(delta.as_bytes())?;
        previous.push_str(delta);
        self.last_was_thinking = Some(is_thinking);
        Ok(())
    }
}

#[cfg(test)]
#[path = "../../unit/interactive/non_interactive_test.rs"]
mod tests;
