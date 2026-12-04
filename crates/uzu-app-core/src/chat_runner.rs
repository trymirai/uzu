use std::sync::Arc;

use nagare::chat::ChatSessionStreamChunk;
use shoji::types::{
    basic::{BackendError, ReasoningEffort, SamplingPolicy},
    session::chat::{ChatContentBlock, ChatMessage, ChatReply, ChatReplyConfig, ChatReplyFinishReason},
};
use uzu::engine::{Engine, ReasoningSupport};

use crate::{
    catalog::CatalogManager,
    conversation_store::{
        ConversationRecord, ConversationStore, MessageSender, MessageVersionRecord, StoredMessage, UNTITLED_CHAT_TITLE,
    },
    error::{AppCoreError, AppCoreResult},
    events::{AppEvent, EventBus, ParsedTextSnapshot},
    logging::{AppLogger, with_engine_log},
    residency::{ResidencyManager, SessionToolsOptions},
    sampling::SamplingPolicyPayload,
    settings::SettingsStore,
    stream_coalescer::StreamCoalescer,
    telemetry::{TelemetryClient, TelemetryEvent},
    tools::{add_naming_instruction, normalize_name, title_prompt},
    transcript::{
        ChatInputMessage, ReplyTextAccumulator, SessionOutputStats, TranscriptBuilder, TranscriptItem,
        build_chat_message, build_history_prefix, map_reply_stats, parsed_from, sanitize_model_text,
    },
};

const TITLE_GEN_TOKENS_LIMIT: u32 = 40;
pub const TITLE_GEN_RUN_ID: &str = "title-gen";

#[derive(Debug, Clone)]
pub struct SendMessageRequest {
    pub run_id: String,
    pub chat_id: Option<String>,
    pub model_ref: String,
    pub user_text: String,
    pub attachment_hashes: Vec<String>,
    pub sampling_policy: Option<SamplingPolicyPayload>,
    pub reasoning_effort: Option<ReasoningEffort>,
    pub model_chat_naming_enabled: Option<bool>,
    pub date_time_tool_enabled: Option<bool>,
    pub chart_tool_enabled: Option<bool>,
    pub enable_tools: bool,
    pub seed: Option<i64>,
    pub persist: bool,
}

#[derive(Debug, Clone)]
pub struct RegenerateRequest {
    pub run_id: String,
    pub chat_id: String,
    pub assistant_message_id: Option<String>,
    pub model_ref: String,
    pub sampling_policy: Option<SamplingPolicyPayload>,
    pub reasoning_effort: Option<ReasoningEffort>,
    pub model_chat_naming_enabled: Option<bool>,
    pub date_time_tool_enabled: Option<bool>,
    pub chart_tool_enabled: Option<bool>,
    pub enable_tools: bool,
    pub seed: Option<i64>,
}

#[derive(Debug, Clone)]
pub struct DirectRunRequest {
    pub run_id: String,
    pub chat_id: String,
    pub model_ref: String,
    pub messages: Vec<ChatInputMessage>,
    pub sampling_policy: Option<SamplingPolicyPayload>,
    pub reasoning_effort: Option<ReasoningEffort>,
    pub model_chat_naming_enabled: Option<bool>,
    pub date_time_tool_enabled: Option<bool>,
    pub chart_tool_enabled: Option<bool>,
    pub enable_tools: bool,
    pub seed: Option<i64>,
}

#[derive(Debug, Clone)]
pub struct RunCompletion {
    pub chat_id: String,
    pub run_id: String,
    pub text: String,
    pub reasoning: String,
    pub stats: SessionOutputStats,
    pub transcript: Vec<TranscriptItem>,
    pub parsed: Option<ParsedTextSnapshot>,
    pub finish_reason: Option<ChatReplyFinishReason>,
    pub chat_name: Option<String>,
}

pub async fn run_chat_turn(
    engine: &Engine,
    catalog: &CatalogManager,
    residency: &Arc<ResidencyManager>,
    conversations: &ConversationStore,
    settings: &SettingsStore,
    events: &Arc<EventBus>,
    telemetry: &TelemetryClient,
    logger: &AppLogger,
    request: SendMessageRequest,
) -> AppCoreResult<RunCompletion> {
    let app_settings = settings.load().unwrap_or_default();
    let model = catalog.find_model_by_reference(engine, &request.model_ref).await?;
    let now = jiff::Timestamp::now().as_millisecond();

    let mut record = if let Some(chat_id) = request.chat_id.as_deref() {
        if let Some(existing) = conversations.get(chat_id)? {
            existing
        } else {
            conversations.create(
                events,
                Some(chat_id.to_string()),
                Some(UNTITLED_CHAT_TITLE.to_string()),
                Some(request.model_ref.clone()),
                Some(model.name()),
            )?
        }
    } else {
        ConversationRecord {
            version: 1,
            id: uuid::Uuid::new_v4().to_string(),
            title: UNTITLED_CHAT_TITLE.to_string(),
            model_repo_id: Some(request.model_ref.clone()),
            model_name: Some(model.name()),
            created_at_ms: now,
            updated_at_ms: now,
            messages: Vec::new(),
        }
    };

    let prefix_inputs: Vec<ChatInputMessage> = record.messages.iter().map(StoredMessage::to_chat_input).collect();
    if request.persist {
        record.messages.push(StoredMessage {
            id: uuid::Uuid::new_v4().to_string(),
            sender: MessageSender::User,
            text: request.user_text.clone(),
            reasoning_text: None,
            model_id: None,
            model_name: None,
            timestamp_ms: now,
            versions: Vec::new(),
            current_version_index: 0,
            attachment_hashes: request.attachment_hashes.clone(),
            stats: None,
            transcript: None,
            parsed: None,
            error: None,
        });
        record.updated_at_ms = now;
        conversations.save(events, &record)?;
    }

    let full_user_text =
        compose_user_text_with_attachments(&request.user_text, &request.attachment_hashes, conversations)?;
    let input_msg = ChatInputMessage {
        role: shoji::types::session::chat::ChatRole::User {},
        content: full_user_text,
        reasoning_content: None,
    };

    let mut all_inputs = prefix_inputs;
    all_inputs.push(input_msg);

    let global_instr =
        (!app_settings.global_instructions.trim().is_empty()).then_some(app_settings.global_instructions.as_str());

    let completion = execute_direct_run_inner(
        engine,
        catalog,
        residency,
        &app_settings,
        events,
        telemetry,
        logger,
        DirectRunRequest {
            run_id: request.run_id.clone(),
            chat_id: record.id.clone(),
            model_ref: request.model_ref.clone(),
            messages: all_inputs,
            sampling_policy: request.sampling_policy.clone(),
            reasoning_effort: request.reasoning_effort,
            model_chat_naming_enabled: request.model_chat_naming_enabled,
            date_time_tool_enabled: request.date_time_tool_enabled,
            chart_tool_enabled: request.chart_tool_enabled,
            enable_tools: request.enable_tools,
            seed: request.seed,
        },
        global_instr,
        if request.persist {
            Some((conversations, &mut record))
        } else {
            None
        },
    )
    .await?;

    if request.persist
        && record.title == UNTITLED_CHAT_TITLE
        && completion.chat_name.is_none()
        && completion.finish_reason != Some(ChatReplyFinishReason::Cancelled)
        && !completion.text.trim().is_empty()
        && let Ok(generated) =
            generate_title(engine, catalog, residency, &request.model_ref, &request.user_text, events, logger).await
        && !generated.is_empty()
    {
        let _ = conversations.rename(events, &record.id, generated);
    }

    Ok(completion)
}

pub async fn regenerate_chat_turn(
    engine: &Engine,
    catalog: &CatalogManager,
    residency: &Arc<ResidencyManager>,
    conversations: &ConversationStore,
    settings: &SettingsStore,
    events: &Arc<EventBus>,
    telemetry: &TelemetryClient,
    logger: &AppLogger,
    request: RegenerateRequest,
) -> AppCoreResult<RunCompletion> {
    let app_settings = settings.load().unwrap_or_default();
    let model = catalog.find_model_by_reference(engine, &request.model_ref).await?;
    let mut record = conversations.get(&request.chat_id)?.ok_or_else(|| AppCoreError::ConversationNotFound {
        id: request.chat_id.clone(),
    })?;

    let target_idx = match request.assistant_message_id.as_deref() {
        Some(id) => {
            record.messages.iter().position(|m| m.id == id && m.sender == MessageSender::Assistant).ok_or_else(
                || AppCoreError::InvalidInput {
                    field: "assistantMessageId",
                    reason: format!("assistant message `{id}` not found"),
                },
            )?
        },
        None => record.messages.iter().rposition(|m| m.sender == MessageSender::Assistant).ok_or_else(|| {
            AppCoreError::InvalidInput {
                field: "assistantMessageId",
                reason: "conversation has no assistant message to regenerate".to_string(),
            }
        })?,
    };

    let mut inputs = Vec::with_capacity(target_idx);
    for (idx, msg) in record.messages[..target_idx].iter().enumerate() {
        let mut input = msg.to_chat_input();
        if msg.sender == MessageSender::User && idx + 1 == target_idx && !msg.attachment_hashes.is_empty() {
            input.content = compose_user_text_with_attachments(&input.content, &msg.attachment_hashes, conversations)?;
        }
        inputs.push(input);
    }

    let global_instr =
        (!app_settings.global_instructions.trim().is_empty()).then_some(app_settings.global_instructions.as_str());

    let completion = execute_direct_run_inner(
        engine,
        catalog,
        residency,
        &app_settings,
        events,
        telemetry,
        logger,
        DirectRunRequest {
            run_id: request.run_id.clone(),
            chat_id: record.id.clone(),
            model_ref: request.model_ref.clone(),
            messages: inputs,
            sampling_policy: request.sampling_policy.clone(),
            reasoning_effort: request.reasoning_effort,
            model_chat_naming_enabled: request.model_chat_naming_enabled,
            date_time_tool_enabled: request.date_time_tool_enabled,
            chart_tool_enabled: request.chart_tool_enabled,
            enable_tools: request.enable_tools,
            seed: request.seed,
        },
        global_instr,
        None,
    )
    .await?;

    let now = jiff::Timestamp::now().as_millisecond();
    if let Some(new_name) = &completion.chat_name {
        record.title = new_name.clone();
    }
    record.model_repo_id = Some(request.model_ref.clone());
    record.model_name = Some(model.name());
    record.updated_at_ms = now;

    let msg = &mut record.messages[target_idx];
    if msg.versions.is_empty() {
        msg.versions.push(MessageVersionRecord {
            id: uuid::Uuid::new_v4().to_string(),
            text: msg.text.clone(),
            reasoning_text: msg.reasoning_text.clone(),
            model_id: msg.model_id.clone().unwrap_or_default(),
            model_name: msg.model_name.clone().unwrap_or_default(),
            timestamp_ms: msg.timestamp_ms,
            attachment_hashes: msg.attachment_hashes.clone(),
            stats: msg.stats.clone(),
            transcript: msg.transcript.clone(),
            parsed: msg.parsed.clone(),
            error: msg.error.clone(),
        });
    }
    let reasoning_text = (!completion.reasoning.trim().is_empty()).then(|| completion.reasoning.clone());
    let next_version = MessageVersionRecord {
        id: uuid::Uuid::new_v4().to_string(),
        text: completion.text.clone(),
        reasoning_text: reasoning_text.clone(),
        model_id: model.identifier.clone(),
        model_name: model.name(),
        timestamp_ms: now,
        attachment_hashes: Vec::new(),
        stats: Some(completion.stats.clone()),
        transcript: Some(completion.transcript.clone()),
        parsed: completion.parsed.clone(),
        error: None,
    };
    msg.versions.push(next_version);
    msg.current_version_index = msg.versions.len() - 1;
    msg.text = completion.text.clone();
    msg.reasoning_text = reasoning_text;
    msg.model_id = Some(model.identifier.clone());
    msg.model_name = Some(model.name());
    msg.timestamp_ms = now;
    msg.stats = Some(completion.stats.clone());
    msg.transcript = Some(completion.transcript.clone());
    msg.parsed = completion.parsed.clone();
    msg.error = None;

    conversations.save(events, &record)?;
    Ok(completion)
}

pub async fn run_direct_stream(
    engine: &Engine,
    catalog: &CatalogManager,
    residency: &Arc<ResidencyManager>,
    settings: &SettingsStore,
    events: &Arc<EventBus>,
    telemetry: &TelemetryClient,
    logger: &AppLogger,
    request: DirectRunRequest,
) -> AppCoreResult<RunCompletion> {
    let app_settings = settings.load().unwrap_or_default();
    execute_direct_run_inner(engine, catalog, residency, &app_settings, events, telemetry, logger, request, None, None)
        .await
}

async fn execute_direct_run_inner(
    engine: &Engine,
    catalog: &CatalogManager,
    residency: &Arc<ResidencyManager>,
    app_settings: &crate::settings::AppSettings,
    events: &Arc<EventBus>,
    telemetry: &TelemetryClient,
    logger: &AppLogger,
    request: DirectRunRequest,
    system_extra_instruction: Option<&str>,
    mut persist_target: Option<(&ConversationStore, &mut ConversationRecord)>,
) -> AppCoreResult<RunCompletion> {
    residency.cancel_idle_timer();
    residency.register_run(&request.run_id);

    let outcome = with_engine_log(async {
        let _run_guard = residency.run_lock.lock().await;
        let model = catalog.find_model_by_reference(engine, &request.model_ref).await?;
        let (session, support, naming, tools_enabled) = residency
            .ensure_session(
                engine,
                &model,
                SessionToolsOptions {
                    model_chat_naming_enabled: request.model_chat_naming_enabled,
                    date_time_tool_enabled: request.date_time_tool_enabled,
                    chart_tool_enabled: request.chart_tool_enabled,
                    seed: request.seed,
                    enable_tools: request.enable_tools,
                    global_chat_naming_enabled: app_settings.model_chat_naming_enabled,
                },
                events,
                logger,
            )
            .await?;

        if residency.cancel_requested(&request.run_id) {
            let stats = map_reply_stats(None);
            events.emit(AppEvent::StreamFinished {
                chat_id: request.chat_id.clone(),
                run_id: request.run_id.clone(),
                text: String::new(),
                stats: stats.clone(),
                finish_reason: Some(ChatReplyFinishReason::Cancelled),
                parsed: None,
                chat_name: None,
                transcript: Vec::new(),
            });
            return Ok(RunCompletion {
                chat_id: request.chat_id.clone(),
                run_id: request.run_id.clone(),
                text: String::new(),
                reasoning: String::new(),
                stats,
                transcript: Vec::new(),
                parsed: None,
                finish_reason: Some(ChatReplyFinishReason::Cancelled),
                chat_name: None,
            });
        }

        let effort = support.effective(request.reasoning_effort);
        let policy = request
            .sampling_policy
            .as_ref()
            .map(SamplingPolicyPayload::to_shoji_policy)
            .unwrap_or_else(|| SamplingPolicy::Default {});
        let reply_config = ChatReplyConfig::create().with_sampling_policy(policy);

        let split_at = request.messages.len().saturating_sub(1);
        let mut prefix_messages = build_history_prefix(&request.messages[..split_at], effort, system_extra_instruction);
        let input_messages: Vec<ChatMessage> = if split_at < request.messages.len() {
            let last = &request.messages[split_at];
            if split_at == 0 && (effort.is_some() || system_extra_instruction.is_some()) {
                let single = build_history_prefix(std::slice::from_ref(last), effort, system_extra_instruction);
                prefix_messages.clear();
                single
            } else {
                vec![build_chat_message(last)]
            }
        } else {
            Vec::new()
        };
        if naming.is_some() && prefix_messages.is_empty() {
            add_naming_instruction(&mut prefix_messages);
        }

        let chat_id_for_cb = request.chat_id.clone();
        let run_id_for_cb = request.run_id.clone();
        let events_for_cb = Arc::clone(events);
        let naming_run = naming.as_ref().map(|n| {
            n.begin(move |title| {
                events_for_cb.emit(AppEvent::StreamChatName {
                    chat_id: chat_id_for_cb.clone(),
                    run_id: run_id_for_cb.clone(),
                    title,
                });
            })
        });

        let tools_active = tools_enabled && session.supports_tool_calls().await;
        telemetry.report(|| TelemetryEvent::InferenceStarted {
            model_id: model.identifier.clone(),
        });

        let stream = session.sync_and_reply_with_stream(prefix_messages, input_messages, reply_config).await?;
        residency.attach_cancel_token(&request.run_id, stream.cancel_token());

        let should_promote_reasoning = effort == Some(ReasoningEffort::Disabled);
        let mut output: Option<ChatReply> = None;
        let mut reply_text = ReplyTextAccumulator::default();
        let mut transcript = TranscriptBuilder::default();
        let mut coalescer = StreamCoalescer::new(request.chat_id.clone(), request.run_id.clone());

        while let Some(chunk) = stream.next().await {
            match chunk {
                ChatSessionStreamChunk::Error {
                    error,
                } => {
                    coalescer.flush(events);
                    transcript.flush_reply(output.as_ref());
                    events.emit(AppEvent::StreamTranscript {
                        chat_id: request.chat_id.clone(),
                        run_id: request.run_id.clone(),
                        items: transcript.items(true),
                    });
                    let readable = match error {
                        nagare::chat::ChatSessionError::Backend {
                            error: BackendError::ContextOverflow {},
                        } => AppCoreError::InvalidInput {
                            field: "context",
                            reason: "Conversation is too long for this model's context window.".to_string(),
                        },
                        other => AppCoreError::ChatSession(other),
                    };
                    return Err(readable);
                },
                ChatSessionStreamChunk::ToolResults {
                    messages,
                } => {
                    coalescer.flush(events);
                    transcript.tool_results(messages);
                    events.emit(AppEvent::StreamTranscript {
                        chat_id: request.chat_id.clone(),
                        run_id: request.run_id.clone(),
                        items: transcript.items(false),
                    });
                },
                ChatSessionStreamChunk::Replies {
                    replies,
                } => {
                    if let Some(reply) = replies.into_iter().next() {
                        let has_text = reply
                            .message
                            .content
                            .iter()
                            .any(|b| matches!(b, ChatContentBlock::Text { value } if !value.is_empty()));
                        let has_reasoning = reply
                            .message
                            .content
                            .iter()
                            .any(|b| matches!(b, ChatContentBlock::Reasoning { value } if !value.is_empty()));
                        let promote_while_streaming =
                            !tools_active && should_promote_reasoning && !has_text && has_reasoning;
                        if let Some(update) = transcript.stream_update(output.as_ref(), &reply, promote_while_streaming)
                        {
                            coalescer.push(update, events);
                        }
                        if reply.finish_reason.is_some() {
                            reply_text.update(&reply);
                        }
                        output = Some(reply);
                    }
                },
            }
        }

        coalescer.flush(events);
        transcript.flush_reply(output.as_ref());
        if let Some(reply) = output.as_ref().filter(|r| r.finish_reason.is_none()) {
            reply_text.update(reply);
        }

        let raw_finish = output.as_ref().and_then(|r| r.finish_reason.clone());
        let promoted_reasoning = should_promote_reasoning
            && reply_text.text.is_empty()
            && !reply_text.reasoning.is_empty()
            && raw_finish != Some(ChatReplyFinishReason::ToolCalls);
        let (text, reasoning) = reply_text.effective(promoted_reasoning);
        let finish_reason = if stream.cancel_token().is_cancelled() {
            Some(ChatReplyFinishReason::Cancelled)
        } else {
            raw_finish
        };
        transcript.set_reasoning_promotion(promoted_reasoning);
        let items = transcript.items(true);
        let stats = map_reply_stats(output.as_ref());
        let sanitized_text = sanitize_model_text(&text);
        let sanitized_reasoning = sanitize_model_text(&reasoning);
        let parsed = parsed_from(&sanitized_text, &sanitized_reasoning);
        let chat_name = naming_run.as_ref().and_then(crate::tools::NamingRun::name);

        if let Some(reply) = &output {
            telemetry.report(|| TelemetryEvent::InferenceFinished {
                model_id: model.identifier.clone(),
                stats: Box::new(reply.stats.clone().into()),
            });
        }

        if let Some((store, record)) = persist_target.take() {
            let now = jiff::Timestamp::now().as_millisecond();
            if let Some(new_name) = &chat_name {
                record.title = new_name.clone();
            }
            let version = MessageVersionRecord {
                id: uuid::Uuid::new_v4().to_string(),
                text: sanitized_text.clone(),
                reasoning_text: (!sanitized_reasoning.trim().is_empty()).then(|| sanitized_reasoning.clone()),
                model_id: model.identifier.clone(),
                model_name: model.name(),
                timestamp_ms: now,
                attachment_hashes: Vec::new(),
                stats: Some(stats.clone()),
                transcript: Some(items.clone()),
                parsed: parsed.clone(),
                error: None,
            };
            record.messages.push(StoredMessage {
                id: uuid::Uuid::new_v4().to_string(),
                sender: MessageSender::Assistant,
                text: sanitized_text.clone(),
                reasoning_text: version.reasoning_text.clone(),
                model_id: Some(model.identifier.clone()),
                model_name: Some(model.name()),
                timestamp_ms: now,
                versions: vec![version],
                current_version_index: 0,
                attachment_hashes: Vec::new(),
                stats: Some(stats.clone()),
                transcript: Some(items.clone()),
                parsed: parsed.clone(),
                error: None,
            });
            record.updated_at_ms = now;
            store.save(events, record)?;
        }

        events.emit(AppEvent::StreamFinished {
            chat_id: request.chat_id.clone(),
            run_id: request.run_id.clone(),
            text: sanitized_text.clone(),
            stats: stats.clone(),
            finish_reason: finish_reason.clone(),
            parsed: parsed.clone(),
            chat_name: chat_name.clone(),
            transcript: items.clone(),
        });

        Ok(RunCompletion {
            chat_id: request.chat_id.clone(),
            run_id: request.run_id.clone(),
            text: sanitized_text,
            reasoning: sanitized_reasoning,
            stats,
            transcript: items,
            parsed,
            finish_reason,
            chat_name,
        })
    })
    .await;

    residency.finish_run(&request.run_id);
    if let Err(err) = &outcome {
        telemetry.report(|| TelemetryEvent::InferenceFailed {
            error: "generation_failed",
        });
        logger.error("chat:run:error", Some(serde_json::json!({ "runId": request.run_id, "error": err.to_string() })));
        events.emit(AppEvent::StreamFailed {
            chat_id: request.chat_id,
            run_id: request.run_id,
            error: err.to_string(),
        });
    }
    residency.rearm_if_resident(Arc::clone(events)).await;
    outcome
}

pub async fn generate_title(
    engine: &Engine,
    catalog: &CatalogManager,
    residency: &Arc<ResidencyManager>,
    model_ref: &str,
    user_text: &str,
    events: &Arc<EventBus>,
    logger: &AppLogger,
) -> AppCoreResult<String> {
    residency.cancel_idle_timer();
    residency.register_run(TITLE_GEN_RUN_ID);
    let result = with_engine_log(async {
        let _run_guard = residency.run_lock.lock().await;
        let model = catalog.find_model_by_reference(engine, model_ref).await?;
        let (session, support, _, _) = residency
            .ensure_session(
                engine,
                &model,
                SessionToolsOptions {
                    model_chat_naming_enabled: Some(false),
                    date_time_tool_enabled: Some(false),
                    chart_tool_enabled: Some(false),
                    enable_tools: false,
                    ..SessionToolsOptions::default()
                },
                events,
                logger,
            )
            .await?;

        if residency.cancel_requested(TITLE_GEN_RUN_ID) || matches!(support, ReasoningSupport::AlwaysOn) {
            return Ok(String::new());
        }

        let messages = build_history_prefix(
            &[ChatInputMessage {
                role: shoji::types::session::chat::ChatRole::User {},
                content: title_prompt(user_text),
                reasoning_content: None,
            }],
            support.cheapest(),
            None,
        );
        let reply_config = ChatReplyConfig::create()
            .with_token_limit(Some(TITLE_GEN_TOKENS_LIMIT))
            .with_sampling_policy(SamplingPolicy::Default {});

        let stream = session.sync_and_reply_with_stream(Vec::new(), messages, reply_config).await?;
        residency.attach_cancel_token(TITLE_GEN_RUN_ID, stream.cancel_token());
        let mut text = String::new();
        while let Some(chunk) = stream.next().await {
            match chunk {
                ChatSessionStreamChunk::Replies {
                    replies,
                } => {
                    if let Some(reply) = replies.into_iter().next() {
                        text = reply.message.text().unwrap_or_default();
                    }
                },
                ChatSessionStreamChunk::Error {
                    error,
                } => return Err(AppCoreError::ChatSession(error)),
                ChatSessionStreamChunk::ToolResults {
                    ..
                } => {},
            }
        }
        if residency.cancel_requested(TITLE_GEN_RUN_ID) {
            return Ok(String::new());
        }
        Ok(normalize_name(&sanitize_model_text(text.trim())).unwrap_or_default())
    })
    .await;

    residency.finish_run(TITLE_GEN_RUN_ID);
    residency.rearm_if_resident(Arc::clone(events)).await;
    result
}

fn compose_user_text_with_attachments(
    user_text: &str,
    attachment_hashes: &[String],
    store: &ConversationStore,
) -> AppCoreResult<String> {
    if attachment_hashes.is_empty() {
        return Ok(user_text.to_string());
    }
    let mut parts = Vec::new();
    for hash in attachment_hashes {
        let bytes = store.load_attachment(hash)?;
        if let Ok(text) = std::str::from_utf8(&bytes) {
            parts.push(format!("```\n{text}\n```"));
        }
    }
    if parts.is_empty() {
        Ok(user_text.to_string())
    } else if user_text.trim().is_empty() {
        Ok(parts.join("\n\n"))
    } else {
        Ok(format!("{}\n\n{user_text}", parts.join("\n\n")))
    }
}
