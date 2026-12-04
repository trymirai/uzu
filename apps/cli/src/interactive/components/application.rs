use iocraft::prelude::*;
use jiff::Timestamp;
use shoji::types::{
    basic::{ReasoningEffort, SamplingParameters},
    model::{Model, ModelSpecialization},
    session::chat::ChatMessage,
};
use uuid::Uuid;
use uzu::{
    engine::Engine,
    storage::{DownloadPhase, DownloadState},
};
use uzu_app_core::{
    ConversationRecord, ConversationStore, EventBus, MessageSender, MessageVersionRecord, StoredMessage,
    parse_reasoning_effort,
};
use uzu_engine::backends::selected_backend;

use crate::{
    common::{
        cli_helpers::{
            build_markdown_transcript, copy_to_clipboard, extract_code_blocks, find_resume_conversation,
            latest_assistant_text, load_global_instructions, open_conversation_store, write_save_target,
        },
        thinking::{ThinkingPreference, ThinkingSupport},
    },
    interactive::{
        components::{
            CommandInput, HistoryCell, HistoryCellType, Logo, Preferences, ReasoningDisplayMode, SelectedModel, Theme,
            TranscriptItem, TranscriptOverlay,
        },
        flows::{
            BlocksFlow, ExitFlow, Flow, FlowEvent, FlowRegistry, HelpFlow, ModelRegistriesFlow, SessionsFlow,
            SettingsFlow, StorageFlow, ThemeFlow,
        },
        helpers::SYMBOL_COMMAND,
        keyboard_enhancement::KeyboardEnhancement,
        sessions::{self, SessionState},
        util::types_text,
    },
};

const HISTORY_LIMIT: usize = 20;

#[derive(Default, Props)]
pub struct ApplicationProps {
    pub engine: Option<Engine>,
    pub model: Option<String>,
    pub reasoning_effort: Option<ReasoningEffort>,
    pub seed: Option<i64>,
    pub no_tools: bool,
    pub instructions: Option<String>,
    pub temperature: Option<f64>,
    pub resume: Option<String>,
    pub no_save: bool,
}

pub struct ModelState {
    pub model: Model,
    pub download_state: DownloadState,
    pub session_state: Option<Box<dyn SessionState>>,
    pub thinking: ThinkingSupport,
    pub sampling_defaults: SamplingParameters,
    /// The thinking effort is baked into the prompt on the first turn and
    /// cannot be changed afterwards.
    pub thinking_locked: bool,
}

pub struct ApplicationState {
    preferences: Preferences,
    /// Session-scoped thinking override from CLI or `/reasoning`; never persisted.
    thinking_override: Option<ThinkingPreference>,
    system_prompt: Option<String>,
    temperature_override: Option<f64>,
    pub seed: Option<i64>,
    pub no_tools: bool,
    pub engine: Engine,
    pub flow: Option<Box<dyn Flow>>,
    pub history: Vec<HistoryCellType>,
    pub registry: FlowRegistry,
    pub model_state: Option<ModelState>,
    conversation_store: Option<ConversationStore>,
    conversation: Option<ConversationRecord>,
    resumed_unseeded: bool,
    pub prompt_history: Vec<String>,
    pub transcript_overlay: bool,
    pub slash_palette_open: bool,
}

impl ApplicationState {
    pub fn load_preferences() -> Result<Preferences, Box<dyn std::error::Error>> {
        Preferences::load()
    }

    pub fn session_state(&self) -> Option<&dyn SessionState> {
        self.model_state.as_ref().and_then(|model_state| model_state.session_state.as_deref())
    }

    pub fn preferences(&self) -> &Preferences {
        &self.preferences
    }

    pub fn thinking(&self) -> ThinkingPreference {
        self.thinking_override.unwrap_or(self.preferences.thinking)
    }

    pub fn reasoning_display(&self) -> ReasoningDisplayMode {
        self.preferences.reasoning_display
    }

    pub fn temperature_override(&self) -> Option<f64> {
        self.temperature_override
    }

    pub fn effective_system_prompt(&self) -> Option<&str> {
        self.system_prompt.as_deref().filter(|prompt| !prompt.trim().is_empty())
    }

    pub fn session_badge(&self) -> String {
        if let Some(record) = &self.conversation {
            let short: String = record.id.chars().take(6).collect();
            format!("#{short}")
        } else if self.conversation_store.is_none() {
            "no-save".to_string()
        } else {
            "new".to_string()
        }
    }

    pub fn reasoning_effort_override(&self) -> Option<ReasoningEffort> {
        self.thinking_override.map(|preference| preference.level)
    }

    pub fn theme(&self) -> &Theme {
        &self.preferences.theme
    }

    pub fn deletable_model(&self) -> Option<&Model> {
        self.model_state
            .as_ref()
            .filter(|model_state| {
                model_state.model.is_downloadable()
                    && model_state.session_state.is_none()
                    && model_state.download_state.can_delete()
            })
            .map(|model_state| &model_state.model)
    }

    pub fn set_preferences(
        &mut self,
        prefs: &Preferences,
    ) -> Result<(), Box<dyn std::error::Error>> {
        if prefs.thinking != self.preferences.thinking {
            self.thinking_override = None;
        }
        self.preferences = prefs.clone();
        self.preferences.store()
    }

    pub fn set_theme(
        &mut self,
        theme: Theme,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let mut preferences = self.preferences.clone();
        preferences.theme = theme;
        self.set_preferences(&preferences)
    }

    pub fn toggle_reasoning_display(&mut self) -> Result<ReasoningDisplayMode, Box<dyn std::error::Error>> {
        let mut preferences = self.preferences.clone();
        preferences.reasoning_display = preferences.reasoning_display.toggled();
        let next = preferences.reasoning_display;
        self.preferences = preferences;
        self.preferences.store()?;
        Ok(next)
    }

    pub fn set_reasoning_display(
        &mut self,
        mode: ReasoningDisplayMode,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let mut preferences = self.preferences.clone();
        preferences.reasoning_display = mode;
        self.preferences = preferences;
        self.preferences.store()
    }

    pub fn reset_conversation(&mut self) {
        self.history.clear();
        self.conversation = None;
        self.resumed_unseeded = false;
        if let Some(model_state) = self.model_state.as_mut() {
            model_state.session_state = None;
            model_state.thinking_locked = false;
        }
    }

    pub fn load_conversation(
        &mut self,
        record: ConversationRecord,
    ) {
        self.history.clear();
        for message in &record.messages {
            match message.sender {
                MessageSender::User => {
                    let text = message.active_text().to_string();
                    self.prompt_history.push(text.clone());
                    self.history.push(HistoryCellType::Request {
                        text,
                    });
                },
                MessageSender::Assistant => {
                    let mut items = Vec::new();
                    if let Some(reasoning) = message.active_reasoning().filter(|r| !r.trim().is_empty()) {
                        items.push(TranscriptItem::Thinking(reasoning.to_string()));
                    }
                    let text = message.active_text().to_string();
                    if !text.is_empty() {
                        items.push(TranscriptItem::Text(text));
                    }
                    if !items.is_empty() {
                        self.history.push(HistoryCellType::ChatTranscript {
                            items,
                            stats: None,
                        });
                    }
                },
            }
        }
        self.resumed_unseeded = !record.messages.is_empty();
        self.conversation = Some(record);
        if let Some(model_state) = self.model_state.as_mut() {
            model_state.session_state = None;
            model_state.thinking_locked = false;
        }
    }

    pub fn take_unseeded_resumed_messages(&mut self) -> Vec<ChatMessage> {
        if !self.resumed_unseeded {
            return Vec::new();
        }
        self.resumed_unseeded = false;
        let Some(record) = self.conversation.as_ref() else {
            return Vec::new();
        };
        record
            .messages
            .iter()
            .map(|msg| {
                let text = msg.active_text().to_string();
                match msg.sender {
                    MessageSender::User => ChatMessage::user().with_text(text),
                    MessageSender::Assistant => {
                        let base = ChatMessage::assistant();
                        let base = match msg.active_reasoning() {
                            Some(reasoning) if !reasoning.trim().is_empty() => {
                                base.with_reasoning(reasoning.to_string())
                            },
                            _ => base,
                        };
                        base.with_text(text)
                    },
                }
            })
            .collect()
    }

    pub fn record_chat_turn(
        &mut self,
        user_text: &str,
        assistant_items: &[TranscriptItem],
        model_id: &str,
        model_name: &str,
    ) {
        let Some(store) = self.conversation_store.as_ref() else {
            return;
        };
        let events = EventBus::new();
        let now = Timestamp::now().as_millisecond();
        if self.conversation.is_none() {
            let title: String = user_text.lines().next().unwrap_or("CLI Chat").trim().chars().take(48).collect();
            let title = if title.is_empty() {
                None
            } else {
                Some(title)
            };
            match store.create(&events, None, title, Some(model_id.to_string()), Some(model_name.to_string())) {
                Ok(created) => self.conversation = Some(created),
                Err(error) => {
                    tracing::warn!("Unable to create conversation record: {error}");
                    return;
                },
            }
        }
        let Some(record) = self.conversation.as_mut() else {
            return;
        };
        let user_id = Uuid::new_v4().to_string();
        record.messages.push(StoredMessage {
            id: user_id.clone(),
            sender: MessageSender::User,
            text: user_text.to_string(),
            reasoning_text: None,
            model_id: Some(model_id.to_string()),
            model_name: Some(model_name.to_string()),
            timestamp_ms: now,
            versions: vec![MessageVersionRecord {
                id: user_id,
                text: user_text.to_string(),
                reasoning_text: None,
                model_id: model_id.to_string(),
                model_name: model_name.to_string(),
                timestamp_ms: now,
                attachment_hashes: Vec::new(),
                stats: None,
                transcript: None,
                parsed: None,
                error: None,
            }],
            current_version_index: 0,
            attachment_hashes: Vec::new(),
            stats: None,
            transcript: None,
            parsed: None,
            error: None,
        });

        let assistant_text = assistant_items
            .iter()
            .filter_map(|item| match item {
                TranscriptItem::Text(value) => Some(value.as_str()),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join("\n");
        let assistant_reasoning = assistant_items
            .iter()
            .filter_map(|item| match item {
                TranscriptItem::Thinking(value) => Some(value.as_str()),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join("\n");
        let reasoning_text = (!assistant_reasoning.is_empty()).then_some(assistant_reasoning);
        let assistant_id = Uuid::new_v4().to_string();
        record.messages.push(StoredMessage {
            id: assistant_id.clone(),
            sender: MessageSender::Assistant,
            text: assistant_text.clone(),
            reasoning_text: reasoning_text.clone(),
            model_id: Some(model_id.to_string()),
            model_name: Some(model_name.to_string()),
            timestamp_ms: now,
            versions: vec![MessageVersionRecord {
                id: assistant_id,
                text: assistant_text,
                reasoning_text,
                model_id: model_id.to_string(),
                model_name: model_name.to_string(),
                timestamp_ms: now,
                attachment_hashes: Vec::new(),
                stats: None,
                transcript: None,
                parsed: None,
                error: None,
            }],
            current_version_index: 0,
            attachment_hashes: Vec::new(),
            stats: None,
            transcript: None,
            parsed: None,
            error: None,
        });
        record.model_repo_id = Some(model_id.to_string());
        record.model_name = Some(model_name.to_string());
        record.updated_at_ms = now;

        if let Err(error) = store.save(&events, record) {
            tracing::warn!("Unable to save conversation turn: {error}");
        }
    }
}

#[component]
pub fn Application(
    props: &ApplicationProps,
    mut hooks: Hooks,
) -> impl Into<AnyElement<'static>> {
    hooks.use_hook(KeyboardEnhancement::default);
    let engine = props.engine.clone().expect("Application requires an engine");
    let resume_arg = props.resume.clone();
    let initial_instructions = props.instructions.clone().or_else(load_global_instructions);
    let conversation_store = if props.no_save {
        None
    } else {
        open_conversation_store().ok()
    };

    let state = hooks.use_state(|| ApplicationState {
        engine,
        preferences: ApplicationState::load_preferences().unwrap_or_else(|error| {
            tracing::warn!("Unable to load or migrate CLI preferences: {error}");
            Preferences::default()
        }),
        thinking_override: props.reasoning_effort.map(|effort| ThinkingPreference {
            level: effort,
            enabled: effort != ReasoningEffort::Disabled,
        }),
        system_prompt: initial_instructions,
        temperature_override: props.temperature,
        seed: props.seed,
        no_tools: props.no_tools,
        flow: None,
        history: Vec::new(),
        registry: build_flow_registry(),
        model_state: None,
        conversation_store,
        conversation: None,
        resumed_unseeded: false,
        prompt_history: Vec::new(),
        transcript_overlay: false,
        slash_palette_open: false,
    });
    let (width, _) = hooks.use_terminal_size();
    let cli_model_arg = props.model.clone();

    hooks.use_future({
        let engine = state.read().engine.clone();
        let mut state = state;
        async move {
            let mut resumed_model_id: Option<String> = None;
            if let Some(target) = resume_arg {
                match open_conversation_store().and_then(|store| find_resume_conversation(&store, &target)) {
                    Ok(Some(record)) => {
                        resumed_model_id = record.model_repo_id.clone();
                        let short: String = record.id.chars().take(8).collect();
                        let title = record.title.clone();
                        state.write().load_conversation(record);
                        state.write().history.push(HistoryCellType::CommandResult {
                            result: format!("Resumed '{title}' [{short}]"),
                        });
                    },
                    Ok(None) => {
                        state.write().history.push(HistoryCellType::CommandResult {
                            result: format!("No matching conversation found for --resume '{target}'"),
                        });
                    },
                    Err(error) => {
                        state.write().history.push(HistoryCellType::CommandResult {
                            result: format!("Unable to resume conversation: {error}"),
                        });
                    },
                }
            }

            let requested_model =
                cli_model_arg.or(resumed_model_id).or_else(|| state.read().preferences().selected_model_id.clone());
            let Some(identifier) = requested_model else {
                state.write().flow = Some(Box::new(ModelRegistriesFlow));
                return;
            };
            resolve_and_select_model(&engine, state, identifier, true).await;
        }
    });

    let on_command = hooks.use_async_handler(move |text: String| async move {
        let mut state = state;

        if let Some(raw_cmd) = text.strip_prefix(SYMBOL_COMMAND) {
            let trimmed = raw_cmd.trim();
            state.write().history.push(HistoryCellType::Command {
                name: trimmed.to_string(),
            });
            handle_slash_command(state, trimmed).await;
            return;
        }

        if text.trim().is_empty() {
            return;
        }
        state.write().prompt_history.push(text.clone());
        state.write().history.push(HistoryCellType::Request {
            text: text.clone(),
        });

        let model_with_download_state = state
            .read()
            .model_state
            .as_ref()
            .map(|model_state| (model_state.model.clone(), model_state.download_state.clone()));
        let (model, download_state) = match model_with_download_state {
            Some(pair) => pair,
            None => {
                state.write().history.push(HistoryCellType::CommandResult {
                    result: "No model is selected — run /model to choose one".to_string(),
                });
                return;
            },
        };

        if model.is_downloadable() && !matches!(download_state.phase, DownloadPhase::Downloaded {}) {
            state.write().history.push(HistoryCellType::CommandResult {
                result: "Model is not downloaded — starting download".to_string(),
            });
            let engine = state.read().engine.clone();
            let downloader = engine.downloader(&model);
            let _ = downloader.resume().await;
            return;
        }

        if model.is_chat_capable() {
            let has_running_session = state.read().session_state().is_some_and(SessionState::is_busy);
            if has_running_session {
                return;
            }
            let Some(session) = sessions::chat::ensure_session(state, &model).await else {
                return;
            };
            sessions::chat::run_session(state, session, text).await;
        } else if model.is_classification_capable() {
            let has_running_session = state.read().session_state().is_some_and(SessionState::is_busy);
            if has_running_session {
                return;
            }
            let Some(session) = sessions::classification::ensure_session(state, &model).await else {
                return;
            };
            sessions::classification::run_session(state, session, text).await;
        } else if model.specializations.contains(&ModelSpecialization::Decision {}) {
            let has_running_session = state.read().session_state().is_some_and(SessionState::is_busy);
            if has_running_session {
                return;
            }
            let Some(session) = sessions::decision::ensure_session(state, &model).await else {
                return;
            };
            sessions::decision::run_session(state, session, text).await;
        } else {
            state.write().history.push(HistoryCellType::CommandResult {
                result: "Model is not supported yet".to_string(),
            });
        }
    });

    hooks.use_terminal_events(move |event| {
        let TerminalEvent::Key(KeyEvent {
            code,
            kind,
            modifiers,
            ..
        }) = event
        else {
            return;
        };
        // A held key repeats, which must not count as pressing a shortcut again.
        if kind != KeyEventKind::Press {
            return;
        }

        if matches!(code, KeyCode::Char('t')) && modifiers.contains(KeyModifiers::CONTROL) {
            let mut state = state;
            let next = !state.read().transcript_overlay;
            state.write().transcript_overlay = next;
            return;
        }

        if matches!(code, KeyCode::Tab)
            && !state.read().transcript_overlay
            && state.read().flow.is_none()
            && !state.read().slash_palette_open
        {
            let mut state = state;
            let mut state_ref = state.write();
            if let Ok(mode) = state_ref.toggle_reasoning_display() {
                state_ref.history.push(HistoryCellType::CommandResult {
                    result: format!("Reasoning display: {}", mode.as_str()),
                });
            }
            return;
        }

        let is_escape = matches!(code, KeyCode::Esc);
        let is_ctrl_c = matches!(code, KeyCode::Char('c')) && !types_text(modifiers);
        if !is_escape && !is_ctrl_c {
            return;
        }

        let mut state = state;
        let mut state = state.write();
        if state.transcript_overlay && is_escape {
            state.transcript_overlay = false;
            return;
        }
        let consumed_by_session =
            match state.model_state.as_mut().and_then(|model_state| model_state.session_state.as_deref_mut()) {
                Some(session_state) if is_escape => session_state.interrupt() || session_state.is_busy(),
                // Ctrl+C stops a reply, and otherwise quits, also while a model loads.
                Some(session_state) => session_state.interrupt(),
                None => false,
            };
        if consumed_by_session {
            return;
        }

        if is_ctrl_c {
            state.flow = Some(Box::new(ExitFlow));
            return;
        }

        // Esc closes a flow but never quits, unlike Ctrl+C and /exit; the input handles the rest.
        if state.flow.is_some() {
            if matches!(state.history.last(), Some(HistoryCellType::Command { .. })) {
                state.history.push(HistoryCellType::CommandResult {
                    result: "Cancelled".to_string(),
                });
            }
            state.flow = None;
        }
    });

    let on_flow_event: Handler<FlowEvent> = Handler::from(move |event: FlowEvent| {
        let mut state = state;
        state.write().history.push(HistoryCellType::CommandResult {
            result: event.result,
        });
        state.write().flow = event.next_flow;
    });

    if state.read().transcript_overlay {
        return element! {
            ContextProvider(value: Context::owned(state)) {
                TranscriptOverlay
            }
        }
        .into_any();
    }

    let input_disabled = state.read().session_state().is_some_and(SessionState::is_busy);
    let input_component: AnyElement<'static> = match state.read().flow.as_ref() {
        Some(flow) => {
            let flow_component = flow.render(on_flow_event);
            element! {
                View(flex_direction: FlexDirection::Column) {
                    View(
                        width: 100pct,
                        height: 1u16,
                        border_style: BorderStyle::Single,
                        border_color: state.read().theme().accent_color,
                        border_edges: Some(Edges::Top),
                    )
                    #(flow_component)
                }
            }
            .into()
        },
        None => element! { CommandInput(disabled: input_disabled, on_submit: on_command) }.into(),
    };

    let visible_history: Vec<HistoryCellType> = {
        let guard = state.read();
        let len = guard.history.len();
        let start = len.saturating_sub(HISTORY_LIMIT);
        guard.history[start..].to_vec()
    };
    let hidden_blocks_count = {
        let guard = state.read();
        let len = guard.history.len();
        let start = len.saturating_sub(HISTORY_LIMIT);
        extract_code_blocks(&guard.history[..start]).len()
    };
    let last_chat_idx = visible_history.iter().rposition(|cell| matches!(cell, HistoryCellType::ChatTranscript { .. }));
    let has_pending_reply = state.read().session_state().and_then(SessionState::pending_history_cell).is_some();

    let mut next_block_index = hidden_blocks_count + 1;
    let history_cell_components: Vec<AnyElement<'static>> = visible_history
        .into_iter()
        .enumerate()
        .map(|(idx, cell)| {
            let block_count = match &cell {
                HistoryCellType::ChatTranscript {
                    ..
                } => extract_code_blocks(std::slice::from_ref(&cell)).len(),
                _ => 0,
            };
            let start_index = next_block_index;
            next_block_index += block_count;
            let is_latest = !has_pending_reply && Some(idx) == last_chat_idx;
            element! {
                HistoryCell(
                    r#type: Some(cell),
                    is_latest_turn: Some(is_latest),
                    code_block_start_index: Some(start_index),
                )
            }
            .into()
        })
        .collect();

    let pending_reply = {
        let state = state.read();
        state.session_state().and_then(SessionState::pending_history_cell)
    };
    let pending_reply_component: AnyElement<'static> = match pending_reply {
        Some(history_cell) => element! {
            HistoryCell(
                r#type: Some(history_cell),
                live: true,
                is_latest_turn: Some(true),
                code_block_start_index: Some(next_block_index),
            )
        }
        .into(),
        None => element! { View }.into(),
    };

    let selected_model_component: AnyElement<'static> = match state.read().model_state.as_ref() {
        Some(model_state) => element! { SelectedModel(key: model_state.model.identifier.clone()) }.into(),
        None => element! { View }.into(),
    };

    element! {
        ContextProvider(value: Context::owned(state)) {
            View(
                flex_direction: FlexDirection::Column,
                width: width,
            ) {
                View(
                    padding_left: state.read().theme().padding(),
                    padding_right: state.read().theme().padding(),
                ) {
                    Logo
                }
                View(
                    flex_direction: FlexDirection::Column
                ) {
                    #(history_cell_components.into_iter())
                }
                #(pending_reply_component)
                View(
                    flex_direction: FlexDirection::Column,
                    column_gap: 0,
                ) {
                    View(height: state.read().theme().padding())
                    #(selected_model_component)
                    #(input_component)
                }
            }
        }
    }
    .into_any()
}

fn build_flow_registry() -> FlowRegistry {
    FlowRegistry::default()
        .register("help", "Show commands and shortcuts", false, || Box::new(HelpFlow))
        .register("model", "Choose or switch the active model", false, || Box::new(ModelRegistriesFlow))
        .register("storage", "Manage downloaded models", false, || Box::new(StorageFlow))
        .register("settings", "Configure thinking and sampling", true, || Box::new(SettingsFlow))
        .register("reasoning", "Set reasoning display or effort", false, || Box::new(HelpFlow))
        .register("system", "Inspect, set, or clear system prompt", false, || Box::new(HelpFlow))
        .register("sessions", "List and resume saved conversations", false, || Box::new(SessionsFlow))
        .register("blocks", "Browse and copy code blocks", false, || Box::new(BlocksFlow))
        .register("copy", "Copy a code block or last reply", false, || Box::new(BlocksFlow))
        .register("save", "Save code block or markdown transcript", false, || Box::new(HelpFlow))
        .register("stats", "Show performance and runtime info", false, || Box::new(HelpFlow))
        .register("new", "Start a new conversation", false, || Box::new(HelpFlow))
        .register("clear", "Clear current conversation context", false, || Box::new(HelpFlow))
        .register("eject", "Unload model session from memory", false, || Box::new(HelpFlow))
        .register("theme", "Choose CLI theme", false, || Box::new(ThemeFlow))
        .register("exit", "Exit the CLI", false, || Box::new(ExitFlow))
        .register("quit", "Exit the CLI", false, || Box::new(ExitFlow))
}

async fn resolve_and_select_model(
    engine: &Engine,
    mut state: State<ApplicationState>,
    identifier: String,
    fallback_to_picker: bool,
) {
    match engine.resolve_model(identifier.clone()).await {
        Ok(Some(model)) => {
            let model_exists = model.is_downloadable()
                || !model.is_on_device()
                || matches!(
                    engine.model_path(&model).await,
                    Some(path) if std::path::Path::new(&path).exists()
                );
            if !model_exists {
                if fallback_to_picker {
                    state.write().flow = Some(Box::new(ModelRegistriesFlow));
                } else {
                    state.write().history.push(HistoryCellType::CommandResult {
                        result: format!("Model path not found for {identifier}"),
                    });
                }
                return;
            }
            let model_name = model.name();
            let model_id = model.identifier.clone();
            let download_state = engine.download_state(&model).await.unwrap_or_default();
            state.write().model_state = Some(ModelState {
                model,
                download_state,
                session_state: None,
                thinking: ThinkingSupport::default(),
                sampling_defaults: SamplingParameters::default(),
                thinking_locked: false,
            });
            if !fallback_to_picker {
                let mut guard = state.write();
                let mut prefs = guard.preferences().clone();
                prefs.selected_model_id = Some(model_id);
                let _ = guard.set_preferences(&prefs);
                guard.history.push(HistoryCellType::CommandResult {
                    result: format!("Switched model to {model_name}"),
                });
            }
        },
        Ok(None) => {
            state.write().history.push(HistoryCellType::CommandResult {
                result: format!("Unknown model: {identifier}"),
            });
            if fallback_to_picker {
                state.write().flow = Some(Box::new(ModelRegistriesFlow));
            }
        },
        Err(error) => {
            state.write().history.push(HistoryCellType::CommandResult {
                result: format!("Failed to load model {identifier}: {error}"),
            });
            if fallback_to_picker {
                state.write().flow = Some(Box::new(ModelRegistriesFlow));
            }
        },
    }
}

async fn handle_slash_command(
    mut state: State<ApplicationState>,
    trimmed: &str,
) {
    let (cmd, arg) = match trimmed.split_once(char::is_whitespace) {
        Some((head, tail)) => (head.trim(), tail.trim()),
        None => (trimmed, ""),
    };

    match cmd {
        "clear" | "new" => {
            state.write().reset_conversation();
            state.write().history.push(HistoryCellType::CommandResult {
                result: "Started a fresh conversation".to_string(),
            });
        },
        "eject" => {
            let mut guard = state.write();
            let had_session = guard.model_state.as_ref().is_some_and(|ms| ms.session_state.is_some());
            if let Some(ms) = guard.model_state.as_mut() {
                ms.session_state = None;
                ms.thinking_locked = false;
            }
            guard.history.push(HistoryCellType::CommandResult {
                result: if had_session {
                    "Ejected active model session".to_string()
                } else {
                    "No active model session to eject".to_string()
                },
            });
        },
        "stats" => {
            let summary = format_runtime_stats(&state.read());
            state.write().history.push(HistoryCellType::CommandResult {
                result: summary,
            });
        },
        "system" | "instructions" => {
            let mut guard = state.write();
            if arg.is_empty() {
                let current = guard.effective_system_prompt().unwrap_or("(none configured)").to_string();
                guard.history.push(HistoryCellType::CommandResult {
                    result: format!("System prompt: {current}"),
                });
            } else if arg.eq_ignore_ascii_case("clear") || arg.eq_ignore_ascii_case("none") {
                guard.system_prompt = None;
                if let Some(ms) = guard.model_state.as_mut() {
                    ms.session_state = None;
                    ms.thinking_locked = false;
                }
                guard.history.push(HistoryCellType::CommandResult {
                    result: "Cleared session system prompt".to_string(),
                });
            } else {
                guard.system_prompt = Some(arg.to_string());
                if let Some(ms) = guard.model_state.as_mut() {
                    ms.session_state = None;
                    ms.thinking_locked = false;
                }
                guard.history.push(HistoryCellType::CommandResult {
                    result: "Updated session system prompt (applies on next message)".to_string(),
                });
            }
        },
        "reasoning" => {
            let msg = if arg.is_empty() {
                let toggle_res = state.write().toggle_reasoning_display();
                match toggle_res {
                    Ok(mode) => {
                        let effort = state.read().thinking().level;
                        format!("Reasoning display: {} (effort: {:?})", mode.as_str(), effort)
                    },
                    Err(error) => format!("Failed to update reasoning display: {error}"),
                }
            } else if let Some(display) = ReasoningDisplayMode::parse(arg) {
                match state.write().set_reasoning_display(display) {
                    Ok(()) => format!("Reasoning display: {}", display.as_str()),
                    Err(error) => format!("Failed to update reasoning display: {error}"),
                }
            } else if let Some(effort) = parse_reasoning_effort(arg) {
                let locked = state.read().model_state.as_ref().is_some_and(|ms| ms.thinking_locked);
                if locked {
                    "Thinking effort is locked for this conversation; use /new or /eject first".to_string()
                } else {
                    state.write().thinking_override = Some(ThinkingPreference {
                        level: effort,
                        enabled: effort != ReasoningEffort::Disabled,
                    });
                    format!("Session reasoning effort: {effort:?}")
                }
            } else {
                format!(
                    "Unknown reasoning option '{arg}'. Use: expanded, collapsed, last, off, disabled, default, low, medium, high, xhigh"
                )
            };
            state.write().history.push(HistoryCellType::CommandResult {
                result: msg,
            });
        },
        "copy" => {
            let history = state.read().history.clone();
            let result = if !arg.is_empty() {
                match arg.parse::<usize>() {
                    Ok(n) => {
                        let blocks = extract_code_blocks(&history);
                        match blocks.into_iter().find(|block| block.index == n) {
                            Some(entry) => match copy_to_clipboard(&entry.code) {
                                Ok(()) => format!("Copied block #{n} ({})", entry.language),
                                Err(error) => format!("Copy failed: {error}"),
                            },
                            None => format!("No code block #{n}"),
                        }
                    },
                    Err(_) => "Usage: /copy [block_number]".to_string(),
                }
            } else {
                let blocks = extract_code_blocks(&history);
                if let Some(entry) = blocks.last() {
                    match copy_to_clipboard(&entry.code) {
                        Ok(()) => format!("Copied latest block #{} ({})", entry.index, entry.language),
                        Err(error) => format!("Copy failed: {error}"),
                    }
                } else if let Some(text) = latest_assistant_text(&history) {
                    match copy_to_clipboard(&text) {
                        Ok(()) => "Copied last assistant reply".to_string(),
                        Err(error) => format!("Copy failed: {error}"),
                    }
                } else {
                    "Nothing to copy yet".to_string()
                }
            };
            state.write().history.push(HistoryCellType::CommandResult {
                result,
            });
        },
        "save" | "save!" => {
            let force = cmd == "save!";
            let parts: Vec<&str> = arg.split_whitespace().collect();
            let history = state.read().history.clone();
            let outcome = match parts.as_slice() {
                [block_str, path_str] => match block_str.parse::<usize>() {
                    Ok(n) => {
                        let blocks = extract_code_blocks(&history);
                        match blocks.into_iter().find(|entry| entry.index == n) {
                            Some(entry) => {
                                match write_save_target(std::path::Path::new(path_str), &entry.code, force) {
                                    Ok(()) => format!("Saved block #{n} to {path_str}"),
                                    Err(error) => error.to_string(),
                                }
                            },
                            None => format!("No code block #{n}"),
                        }
                    },
                    Err(_) => "Usage: /save [block_number] <path>".to_string(),
                },
                [path_str] => {
                    let guard = state.read();
                    let title = guard.conversation.as_ref().map(|record| record.title.as_str());
                    let model_name = guard.model_state.as_ref().map(|ms| ms.model.name());
                    let model_id = guard.model_state.as_ref().map(|ms| ms.model.identifier.as_str());
                    let md = build_markdown_transcript(&history, title, model_name.as_deref(), model_id);
                    drop(guard);
                    match write_save_target(std::path::Path::new(path_str), &md, force) {
                        Ok(()) => format!("Saved transcript to {path_str}"),
                        Err(error) => error.to_string(),
                    }
                },
                _ => "Usage: /save [block_number] <path> (or /save! to overwrite)".to_string(),
            };
            state.write().history.push(HistoryCellType::CommandResult {
                result: outcome,
            });
        },
        "model" | "models" => {
            if arg.is_empty() {
                state.write().flow = Some(Box::new(ModelRegistriesFlow));
            } else {
                let engine = state.read().engine.clone();
                resolve_and_select_model(&engine, state, arg.to_string(), false).await;
            }
        },
        "theme" if !arg.is_empty() => {
            if let Some(theme) = Theme::from_name(&arg.to_ascii_lowercase()) {
                let name = theme.name.clone();
                let res = state.write().set_theme(theme);
                let msg = match res {
                    Ok(()) => format!("Theme: {name}"),
                    Err(error) => format!("Failed to save theme: {error}"),
                };
                state.write().history.push(HistoryCellType::CommandResult {
                    result: msg,
                });
            } else {
                state.write().history.push(HistoryCellType::CommandResult {
                    result: format!("Unknown theme '{arg}'. Available: blue, green, yellow, red, purple"),
                });
            }
        },
        other => {
            let registry = state.read().registry.clone();
            let model_loaded = state.read().model_state.is_some();
            match registry.command(other) {
                Some(command) if command.requires_model && !model_loaded => {
                    state.write().history.push(HistoryCellType::CommandResult {
                        result: "Load a model first to open settings".to_string(),
                    });
                },
                Some(command) => state.write().flow = Some((command.factory)()),
                None => state.write().history.push(HistoryCellType::CommandResult {
                    result: format!("Unknown command: /{other} (try /help)"),
                }),
            }
        },
    }
}

fn format_runtime_stats(state: &ApplicationState) -> String {
    let model = state
        .model_state
        .as_ref()
        .map(|ms| format!("{} ({})", ms.model.name(), ms.model.identifier))
        .unwrap_or_else(|| "none".to_string());
    let turns = state.history.iter().filter(|cell| matches!(cell, HistoryCellType::ChatTranscript { .. })).count();
    let last_stats = state.history.iter().rev().find_map(|cell| match cell {
        HistoryCellType::ChatTranscript {
            stats: Some(stats),
            ..
        } => Some(stats),
        _ => None,
    });
    let mut lines = vec![
        format!("backend: {}", selected_backend()),
        format!("model: {model}"),
        format!("reasoning display: {}", state.reasoning_display().as_str()),
        format!("turns: {turns}"),
    ];
    if let Some(stats) = last_stats {
        if let Some(tps) = stats.generate_tokens_per_second {
            lines.push(format!("last decode: {tps:.2} t/s"));
        }
        if let Some(prefill) = stats.prefill_tokens_per_second {
            lines.push(format!("last prefill: {prefill:.2} t/s"));
        }
        if let Some(ttft) = stats.time_to_first_token {
            lines.push(format!("last ttft: {ttft:.2} s"));
        }
        if let Some(mem) = stats.memory_used_bytes {
            let gb = mem.max(0) as f64 / 1024.0 / 1024.0 / 1024.0;
            lines.push(format!("memory used: {gb:.2} GB"));
        }
    }
    lines.join(" · ")
}
