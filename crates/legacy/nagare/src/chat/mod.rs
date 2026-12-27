#[cfg(not(target_family = "wasm"))]
use tracing::instrument::WithSubscriber;
#[cfg(feature = "bindings-napi")]
mod bindings_napi;
#[cfg(feature = "bindings-pyo3")]
mod bindings_pyo3;
#[cfg(all(feature = "bindings-wasm", target_arch = "wasm32"))]
mod bindings_wasm;
mod chat_instance;
mod error;
mod image;
pub mod message;
pub mod token;
pub mod tool_call;
#[cfg(test)]
mod tool_cancellation_tests;

use std::{any::Any, panic::AssertUnwindSafe, sync::Arc};

pub use chat_instance::{ChatInstance, ChatInstanceKind};
pub use error::ChatSessionError;
use futures::{FutureExt, StreamExt};
use indexmap::IndexMap;
use serde::{Deserialize, Serialize};
use shoji::{
    traits::{
        Backend,
        backend::chat_message::{Output as BackendOutput, ToolCallState},
    },
    types::{
        basic::{CancelToken, SamplingParameters, ToolCall, ToolDescription, ToolNamespace, Value, parse_lenient_json},
        model::{Checkpoint, Model},
        session::chat::{
            ChatConfig, ChatContentBlock, ChatMessage, ChatReply, ChatReplyConfig, ChatReplyFinishReason,
            ChatReplySpeculatorStats, ChatReplyStats, ChatRole, ReplyEnergy,
        },
    },
};
use tokio::sync::{Mutex, mpsc, mpsc::UnboundedSender};
use tokio_util::sync::CancellationToken;
use tracing::Instrument;
use uuid::Uuid;

#[cfg(feature = "bindings-uniffi")]
use crate::tool::bindings_uniffi::ForeignTool;
use crate::tool::{func_def::ToolDescriptor, registry::ToolRegistry};

pub type MongrelKVValidator = Arc<dyn Fn(Arc<dyn Any + Send + Sync>) -> Result<(), String> + Send + Sync>;

#[mirai_bindings::export(Enumeration)]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ChatSessionStreamChunk {
    Replies {
        replies: Vec<ChatReply>,
    },
    Error {
        error: ChatSessionError,
    },
    ToolResults {
        messages: Vec<ChatMessage>,
    },
}

#[mirai_bindings::export(Class(Stream))]
#[derive(Clone)]
pub struct ChatSessionStream {
    receiver: Arc<Mutex<mpsc::UnboundedReceiver<ChatSessionStreamChunk>>>,
    cancel_token: CancelToken,
}

#[mirai_bindings::export(Implementation)]
impl ChatSessionStream {
    #[mirai_bindings::export(Method(StreamNext))]
    pub async fn next(&self) -> Option<ChatSessionStreamChunk> {
        self.receiver.lock().await.recv().await
    }

    #[mirai_bindings::export(Method(Getter))]
    pub fn cancel_token(&self) -> CancelToken {
        self.cancel_token.clone()
    }
}

#[mirai_bindings::export(Enumeration)]
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ChatSessionState {
    Idle,
    Generation,
    ToolCalling,
    Resetting,
}

enum Instance {
    Token(token::Session),
    Message(message::Session),
}

impl Instance {
    pub fn peak_memory_usage(&self) -> Option<usize> {
        match self {
            Instance::Token(session) => session.peak_memory_usage(),
            Instance::Message(session) => session.peak_memory_usage(),
        }
    }

    pub fn supports_tool_calls(&self) -> bool {
        match self {
            Instance::Token(session) => session.supports_tool_calls(),
            Instance::Message(session) => session.supports_tool_calls(),
        }
    }

    pub fn supports_multiple_tool_calls(&self) -> bool {
        match self {
            Instance::Token(session) => session.supports_multiple_tool_calls(),
            Instance::Message(session) => session.supports_multiple_tool_calls(),
        }
    }

    pub fn sampling_defaults(&self) -> Option<SamplingParameters> {
        match self {
            Instance::Token(session) => Some(session.sampling_defaults()),
            Instance::Message(_) => None,
        }
    }
}

#[mirai_bindings::export(Class)]
#[derive(Clone)]
pub struct ChatSession {
    instance: Arc<Mutex<Instance>>,
    state: Arc<Mutex<ChatSessionState>>,
    messages: Arc<Mutex<Vec<ChatMessage>>>,
    tool_registry: Option<Arc<Mutex<ToolRegistry>>>,
}

impl ChatSession {
    pub async fn new(
        backend: Arc<dyn Backend>,
        config: ChatConfig,
        model: Model,
        checkpoint: Option<Checkpoint>,
    ) -> Result<Self, ChatSessionError> {
        let instance = ChatInstance::new(backend, config, model, checkpoint).await?;
        Self::with_instance(&instance).await
    }

    pub async fn with_instance(instance: &ChatInstance) -> Result<Self, ChatSessionError> {
        Self::with_instance_and_energy(instance, true).await
    }

    pub async fn with_instance_and_energy(
        instance: &ChatInstance,
        measure_energy: bool,
    ) -> Result<Self, ChatSessionError> {
        let model = instance.model();

        let instance_future = {
            let instance = instance.clone();
            async move {
                match instance.kind() {
                    ChatInstanceKind::Token(shared) => token::Session::with_instance(
                        shared,
                        instance.reference(),
                        instance.checkpoint(),
                        &model,
                        measure_energy,
                    )
                    .await
                    .map(Instance::Token),
                    ChatInstanceKind::Message(shared) => {
                        message::Session::with_instance(shared).await.map(Instance::Message)
                    },
                }
            }
        };
        #[cfg(not(target_family = "wasm"))]
        let instance =
            tokio::spawn(instance_future.with_current_subscriber()).await.map_err(ChatSessionError::backend)??;
        #[cfg(target_family = "wasm")]
        let instance = instance_future.await?;

        let supports_tool_calls = instance.supports_tool_calls();
        Ok(Self {
            instance: Arc::new(Mutex::new(instance)),
            state: Arc::new(Mutex::new(ChatSessionState::Idle)),
            messages: Arc::new(Mutex::new(Vec::new())),
            tool_registry: supports_tool_calls.then(|| Arc::new(Mutex::new(ToolRegistry::new()))),
        })
    }

    pub async fn peak_memory_usage(&self) -> Option<usize> {
        self.instance.lock().await.peak_memory_usage()
    }

    pub async fn active_isolation_salt(&self) -> Option<String> {
        let guard = self.instance.lock().await;
        match &*guard {
            Instance::Token(session) => session.active_isolation_salt().map(str::to_owned),
            Instance::Message(_) => None,
        }
    }

    pub async fn set_standard_isolation_salt(
        &self,
        isolation_salt: String,
    ) {
        let mut guard = self.instance.lock().await;
        if let Instance::Token(session) = &mut *guard {
            session.set_standard_isolation_salt(isolation_salt);
        }
    }

    pub async fn mongrelkv_validator(&self) -> Option<MongrelKVValidator> {
        let guard = self.instance.lock().await;
        match &*guard {
            Instance::Token(session) => Some(session.mongrelkv_validator()),
            Instance::Message(_) => None,
        }
    }

    /// Atomically hydrate a verified MongrelKV page payload into the underlying
    /// local token-backend session state while idle.
    pub async fn hydrate_mongrelkv(
        &self,
        payload: Arc<dyn Any + Send + Sync>,
        isolation_salt: String,
    ) -> Result<(), ChatSessionError> {
        {
            let state = self.state.lock().await;
            if *state != ChatSessionState::Idle {
                return Err(ChatSessionError::UnableToPerformOperationInCurrentState {});
            }
        }
        let mut guard = self.instance.lock().await;
        match &mut *guard {
            Instance::Token(session) => session.hydrate_mongrelkv(payload, isolation_salt).await,
            Instance::Message(_) => {
                Err(ChatSessionError::backend("MongrelKV hydration is only supported on local token backends"))
            },
        }
    }

    pub async fn add_tool(
        &mut self,
        descriptor: impl Into<ToolDescriptor>,
    ) -> Result<(), ChatSessionError> {
        self.add_tools(vec![descriptor.into()]).await
    }

    pub async fn add_tools(
        &mut self,
        descriptors: Vec<ToolDescriptor>,
    ) -> Result<(), ChatSessionError> {
        if descriptors.is_empty() {
            return Ok(());
        }
        let Some(registry) = self.tool_registry.as_ref() else {
            return Err(ChatSessionError::backend("Tool calls are not supported by this model"));
        };

        // register first so the owned set covers both prior and incoming definitions;
        // an incoming name must displace a stale caller-provided declaration too
        let owned_namespaces = {
            let mut registry_guard = registry.lock().await;
            for desc in descriptors {
                registry_guard.add_function(desc)
            }
            registry_guard.get_namespaces()
        };

        let mut messages_guard = self.messages.lock().await;
        let messages_empty = messages_guard.is_empty();
        if !messages_empty {
            messages_guard.retain_mut(|message| {
                if message.role == (ChatRole::Developer {}) {
                    let original_len = message.content.len();
                    // strip only registry-owned declarations; callers may declare
                    // tools they execute themselves, which must stay visible
                    message.content.retain_mut(|content| {
                        let ChatContentBlock::Tools {
                            namespaces,
                        } = content
                        else {
                            return true;
                        };
                        remove_owned_tools(namespaces, &owned_namespaces);
                        !namespaces.is_empty()
                    });
                    original_len == message.content.len() || !message.content.is_empty()
                } else {
                    true
                }
            });
        }
        drop(messages_guard);

        if !messages_empty {
            let mut instance_guard = self.instance.lock().await;
            match &mut *instance_guard {
                Instance::Token(session) => session.reset().await?,
                Instance::Message(session) => session.reset().await?,
            };
        }

        Ok(())
    }

    /// Streams one model turn into `sender`.
    /// Returns the turn's replies, or `None` when the turn must not continue (the stream errored or the receiver was dropped).
    async fn send_input(
        &self,
        sender: &UnboundedSender<ChatSessionStreamChunk>,
        input: Vec<ChatMessage>,
        config: ChatReplyConfig,
        cancel_token: CancellationToken,
        completed_stats: &mut Vec<ChatReplyStats>,
    ) -> Option<Vec<ChatReply>> {
        // prepare all messages
        let (history, all_messages) = {
            let mut messages_guard = self.messages.lock().await;
            let history = messages_guard.clone();
            messages_guard.extend(input);

            // register tools if needed
            if let Some(ref registry) = self.tool_registry {
                let namespaces = registry.lock().await.get_namespaces();
                if !namespaces.is_empty() {
                    merge_registered_tools(&mut messages_guard, namespaces);
                }
            }

            (history, messages_guard.clone())
        };

        let mut outputs: IndexMap<u32, ChatReply> = IndexMap::new();
        let mut interrupted = false;
        let mut generated_tool_call_identifiers: Vec<Option<String>> = Vec::new();
        let mut latest_stats: Option<ChatReplyStats> = None;

        let mut instance = self.instance.lock().await;
        let mut stream = match &mut *instance {
            Instance::Token(session) => session.stream(&all_messages, config, cancel_token).await,
            Instance::Message(session) => session.stream(&all_messages, config, cancel_token),
        };
        while let Some(partial_output) = stream.next().await {
            match partial_output {
                Ok(backend_output) => {
                    // prepare reply
                    let message = build_message(&backend_output, &mut generated_tool_call_identifiers);
                    let finish_reason = backend_output.finish_reason;
                    let output = ChatReply {
                        message: message.clone(),
                        stats: aggregate_stats(completed_stats, &backend_output.stats),
                        finish_reason: finish_reason.clone(),
                    };
                    latest_stats = Some(backend_output.stats);

                    // add output to messages list
                    let mut messages_guard = self.messages.lock().await;
                    let is_new = outputs.insert(0, output).is_none();
                    if is_new {
                        messages_guard.push(message.clone());
                    } else if let Some(last) = messages_guard.last_mut() {
                        *last = message.clone();
                    }
                    drop(messages_guard);

                    // send new output
                    if sender
                        .send(ChatSessionStreamChunk::Replies {
                            replies: outputs.values().cloned().collect(),
                        })
                        .is_err()
                    {
                        interrupted = true;
                        break;
                    }
                    // Buffered tokens can be ready without suspending. Let consumers
                    // process updates between them.
                    tokio::task::yield_now().await;
                    if finish_reason.is_some() {
                        break;
                    }
                },
                Err(error) => {
                    if outputs.is_empty() {
                        *self.messages.lock().await = history;
                    }
                    let _ = sender.send(ChatSessionStreamChunk::Error {
                        error,
                    });
                    interrupted = true;
                    break;
                },
            }
        }
        drop(stream);
        drop(instance);

        if !interrupted && let Some(stats) = latest_stats {
            completed_stats.push(stats);
        }

        (!interrupted).then(|| outputs.into_values().collect())
    }

    async fn execute_turn(
        &self,
        sender: UnboundedSender<ChatSessionStreamChunk>,
        input: Vec<ChatMessage>,
        config: ChatReplyConfig,
        cancel_token: CancellationToken,
    ) {
        // check state
        if !self.try_transition(ChatSessionState::Idle, ChatSessionState::Generation).await {
            let _ = sender.send(ChatSessionStreamChunk::Error {
                error: ChatSessionError::UnableToPerformOperationInCurrentState {},
            });
            return;
        }

        let mut tool_turns: u32 = 0;
        let mut next_input = input;
        let mut completed_stats = Vec::new();

        loop {
            // send message
            let turn_input = std::mem::take(&mut next_input);
            let Some(turn_replies) =
                self.send_input(&sender, turn_input, config.clone(), cancel_token.clone(), &mut completed_stats).await
            else {
                break;
            };

            // check for tool calls and execute if needed
            if let Some(last_reply) = turn_replies.last()
                && last_reply.finish_reason == Some(ChatReplyFinishReason::ToolCalls)
                && !cancel_token.is_cancelled()
            {
                let mut tool_calls = last_reply.message.tool_calls();
                // a candidate is a call the parser could not finalize; executing only the
                // finished subset would run a partial batch, so hand the turn back to the caller
                let has_unfinished_candidates = last_reply
                    .message
                    .content
                    .iter()
                    .any(|block| matches!(block, ChatContentBlock::ToolCallCandidate { .. }));

                let supports_multiple_tool_calls = self.instance.lock().await.supports_multiple_tool_calls();
                if !supports_multiple_tool_calls && tool_calls.len() > 1 {
                    tool_calls.truncate(1);
                    // Sanitize history before any early return below. The caller may
                    // own one of the calls, but single-call templates still cannot
                    // re-encode an assistant message containing the extras.
                    if let Some(last_message) = self.messages.lock().await.last_mut() {
                        retain_first_tool_call(last_message);
                    }
                }

                if has_unfinished_candidates || !self.has_registered_tool_functions(&tool_calls).await {
                    break;
                }

                if let Some(limit) = config.tool_turn_limit {
                    if tool_turns >= limit {
                        let _ = sender.send(ChatSessionStreamChunk::Error {
                            error: ChatSessionError::ToolTurnLimitExceeded {
                                limit,
                            },
                        });
                        break;
                    }
                    tool_turns += 1;
                }

                if self.try_transition(ChatSessionState::Generation, ChatSessionState::ToolCalling).await {
                    let tool_messages = tokio::select! {
                        tool_messages = self.execute_tool_calls(tool_calls) => tool_messages,
                        _ = cancel_token.cancelled() => break,
                        _ = sender.closed() => {
                            cancel_token.cancel();
                            break;
                        },
                    };
                    if self.try_transition(ChatSessionState::ToolCalling, ChatSessionState::Generation).await {
                        if tool_messages.is_empty() {
                            break;
                        }
                        // Publish completed tools before the next prefill, and retain
                        // their results even if cancellation arrives before it starts.
                        self.messages.lock().await.extend(tool_messages.clone());
                        if sender
                            .send(ChatSessionStreamChunk::ToolResults {
                                messages: tool_messages,
                            })
                            .is_err()
                            || cancel_token.is_cancelled()
                        {
                            break;
                        }
                        // Native prefill can block the next poll. Let consumers
                        // render the completed tool before starting that work.
                        tokio::task::yield_now().await;
                        if cancel_token.is_cancelled() || sender.is_closed() {
                            break;
                        }
                    } else {
                        return;
                    }
                } else {
                    return;
                }
            } else {
                break;
            }
        }

        // a canceled turn can leave the stored assistant tool-call reply without a matching tool result;
        // drop it so the history stays a valid tool-call sequence
        if cancel_token.is_cancelled() {
            let mut messages_guard = self.messages.lock().await;
            let unresolved = messages_guard.last().is_some_and(|message| {
                message.role == (ChatRole::Assistant {})
                    && message.content.iter().any(|block| {
                        matches!(block, ChatContentBlock::ToolCall { .. } | ChatContentBlock::ToolCallCandidate { .. })
                    })
            });
            if unresolved {
                messages_guard.pop();
            }
        }

        *self.state.lock().await = ChatSessionState::Idle;
    }

    async fn has_registered_tool_functions(
        &self,
        tool_calls: &[ToolCall],
    ) -> bool {
        let Some(ref registry) = self.tool_registry else {
            return false;
        };
        let registry_guard = registry.lock().await;
        !tool_calls.is_empty() && tool_calls.iter().all(|call| registry_guard.get_function(&call.name).is_some())
    }

    async fn execute_tool_calls(
        &self,
        tool_calls: Vec<ToolCall>,
    ) -> Vec<ChatMessage> {
        if tool_calls.is_empty() {
            return vec![];
        }
        let Some(ref registry) = self.tool_registry else {
            return vec![];
        };

        let executions = tool_calls.into_iter().map(|call| async move {
            let func = {
                let registry_guard = registry.lock().await;
                registry_guard.get_function(&call.name).cloned()
            };
            let value = if let Some(func) = func {
                // a panicking tool must not unwind the turn task: the stream would close as a success while the session stays stuck in ToolCalling
                match AssertUnwindSafe(func.execute(call.arguments)).catch_unwind().await {
                    Ok(Ok(value)) => value,
                    Ok(Err(err)) => Value::from(serde_json::json!({
                        "error": err.to_string(),
                    })),
                    Err(panic) => Value::from(serde_json::json!({
                        "error": format!("Tool '{}' panicked: {}", call.name, panic_message(panic.as_ref())),
                    })),
                }
            } else {
                Value::from(serde_json::json!({
                    "error": format!("Unknown function: {}", call.name),
                }))
            };

            // chat templates expect tool results as plain text, one message per call
            ChatMessage::tool().with_block(ChatContentBlock::ToolCallResult {
                identifier: call.identifier.clone(),
                name: Some(call.name.clone()),
                value,
            })
        });
        // results stay in call order even though the calls run concurrently
        futures::future::join_all(executions).await
    }

    /// Atomically switches state from `from` to `to`.
    /// Returns false (leaving state untouched) if the current state differs.
    async fn try_transition(
        &self,
        from: ChatSessionState,
        to: ChatSessionState,
    ) -> bool {
        let mut state_guard = self.state.lock().await;
        if *state_guard == from {
            *state_guard = to;
            true
        } else {
            false
        }
    }
}

#[cfg(feature = "bindings-uniffi")]
#[uniffi::export(async_runtime = "tokio")]
impl ChatSession {
    pub async fn add_foreign_tool(
        &self,
        tool: Arc<ForeignTool>,
    ) -> Result<(), ChatSessionError> {
        let mut session = self.clone();
        session.add_tool(tool.descriptor()).await
    }

    pub async fn add_foreign_tools(
        &self,
        tools: Vec<Arc<ForeignTool>>,
    ) -> Result<(), ChatSessionError> {
        let descriptors = tools.iter().map(|tool| tool.descriptor()).collect();
        let mut session = self.clone();
        session.add_tools(descriptors).await
    }
}

#[mirai_bindings::export(Implementation)]
impl ChatSession {
    #[mirai_bindings::export(Method(Getter))]
    pub async fn state(&self) -> ChatSessionState {
        *self.state.lock().await
    }

    #[mirai_bindings::export(Method(Getter))]
    pub async fn messages(&self) -> Vec<ChatMessage> {
        self.messages.lock().await.clone()
    }

    #[mirai_bindings::export(Method(Getter))]
    pub async fn supports_tool_calls(&self) -> bool {
        self.tool_registry.is_some()
    }

    #[mirai_bindings::export(Method(Getter))]
    pub async fn sampling_defaults(&self) -> Option<SamplingParameters> {
        self.instance.lock().await.sampling_defaults()
    }

    #[mirai_bindings::export(Method)]
    pub async fn reset(&self) -> Result<(), ChatSessionError> {
        {
            let mut state = self.state.lock().await;
            match *state {
                ChatSessionState::Idle | ChatSessionState::ToolCalling => {
                    *state = ChatSessionState::Resetting;
                },
                ChatSessionState::Generation | ChatSessionState::Resetting => {
                    return Err(ChatSessionError::UnableToPerformOperationInCurrentState {});
                },
            }
        }

        let result = {
            let mut guard = self.instance.lock().await;
            match &mut *guard {
                Instance::Token(session) => session.reset().await,
                Instance::Message(session) => session.reset().await,
            }
        };

        self.messages.lock().await.clear();
        *self.state.lock().await = ChatSessionState::Idle;

        result
    }

    #[mirai_bindings::export(Method)]
    pub async fn reply(
        &self,
        input: Vec<ChatMessage>,
        config: ChatReplyConfig,
    ) -> Result<Vec<ChatReply>, ChatSessionError> {
        let stream = self.reply_with_stream(input, config).await;
        let mut outputs: Option<Vec<ChatReply>> = None;
        while let Some(progress) = stream.next().await {
            match progress {
                ChatSessionStreamChunk::Replies {
                    replies,
                } => outputs = Some(replies.clone()),
                ChatSessionStreamChunk::Error {
                    error,
                } => return Err(error),
                ChatSessionStreamChunk::ToolResults {
                    ..
                } => {},
            }
        }
        outputs.ok_or(ChatSessionError::NoResponse {})
    }

    #[mirai_bindings::export(Method)]
    pub async fn reply_with_stream(
        &self,
        input: Vec<ChatMessage>,
        config: ChatReplyConfig,
    ) -> ChatSessionStream {
        let cancel_token_to_return = CancelToken::new();
        let cancel_token = cancel_token_to_return.inner().clone();
        let (sender, receiver) = mpsc::unbounded_channel();
        let session = self.clone();
        let turn = async move { session.execute_turn(sender, input, config, cancel_token).await }.in_current_span();
        #[cfg(feature = "bindings-pyo3")]
        bindings_pyo3::spawn_with_current_task_locals(turn);
        #[cfg(not(feature = "bindings-pyo3"))]
        kiban::rt::spawn(turn);
        ChatSessionStream {
            receiver: Arc::new(Mutex::new(receiver)),
            cancel_token: cancel_token_to_return,
        }
    }
}

fn build_message(
    output: &BackendOutput,
    generated_tool_call_identifiers: &mut Vec<Option<String>>,
) -> ChatMessage {
    let mut message = ChatMessage::assistant();
    if let Some(reasoning) = &output.reasoning {
        message = message.with_reasoning(reasoning.clone());
    }
    if let Some(text) = &output.text {
        message = message.with_text(text.clone());
    }
    for (index, tool_call) in output.tool_calls.iter().enumerate() {
        let supplied_identifier = match tool_call {
            ToolCallState::Finished(call) => call.identifier.clone(),
            ToolCallState::Candidate(_) => None,
        };
        if generated_tool_call_identifiers.len() <= index {
            generated_tool_call_identifiers.resize(index + 1, None);
        }
        let identifier = generated_tool_call_identifiers[index]
            .get_or_insert_with(|| supplied_identifier.unwrap_or_else(|| Uuid::new_v4().to_string()))
            .clone();
        message = match tool_call {
            ToolCallState::Candidate(candidate) => message.with_block(ChatContentBlock::ToolCallCandidate {
                value: Value::from(serde_json::Value::String(candidate.clone())),
                identifier: Some(identifier),
            }),
            ToolCallState::Finished(tool_call) => message.with_tool_call(ToolCall {
                identifier: Some(identifier),
                name: tool_call.name.clone(),
                arguments: normalize_tool_call_arguments(tool_call.arguments.clone()),
            }),
        };
    }
    message
}

/// Key wrapping tool call arguments that survived no parsing attempt, so
/// templates always see an object and clients can recognize the failure.
pub const UNPARSED_ARGUMENTS_KEY: &str = "__uzu_unparsed_arguments";

/// Canonicalizes tool call arguments to a compact JSON object. Models sometimes
/// emit arguments as a string containing the object (with unescaped control
/// characters or quotes inside), which clients reject and templates cannot
/// iterate; unparseable remnants are wrapped so templates always see an object.
pub fn normalize_tool_call_arguments(arguments: Value) -> Value {
    let mut parsed = match parse_lenient_json(&arguments.json) {
        Some(parsed) => parsed,
        None => serde_json::Value::String(arguments.json.clone()),
    };
    if let serde_json::Value::String(inner) = &parsed
        && let Some(unwrapped) = parse_lenient_json(inner)
    {
        parsed = unwrapped;
    }
    if !parsed.is_object() {
        parsed = serde_json::json!({ UNPARSED_ARGUMENTS_KEY: parsed });
    }
    Value {
        json: parsed.to_string(),
    }
}

fn aggregate_stats(
    completed: &[ChatReplyStats],
    current: &ChatReplyStats,
) -> ChatReplyStats {
    let stats = completed.iter().chain(std::iter::once(current)).collect::<Vec<_>>();
    let speculator_stats = aggregate_speculator_stats(&stats);

    ChatReplyStats {
        duration: stats.iter().map(|stats| stats.duration).sum(),
        time_to_first_token: stats.iter().find_map(|stats| stats.time_to_first_token),
        prefill_tokens_per_second: aggregate_prefill_rate(&stats),
        generate_tokens_per_second: aggregate_generate_rate(&stats),
        tokens_count_input: sum_optional_u32(&stats, |stats| stats.tokens_count_input),
        tokens_count_input_cached: sum_optional_u32(&stats, |stats| stats.tokens_count_input_cached),
        tokens_count_output: sum_optional_u32(&stats, |stats| stats.tokens_count_output),
        memory_used_bytes: stats.iter().filter_map(|stats| stats.memory_used_bytes).max(),
        speculator_stats,
        input_energy: aggregate_input_energy(&stats),
        output_energy: aggregate_output_energy(&stats),
    }
}

fn aggregate_speculator_stats(stats: &[&ChatReplyStats]) -> Option<ChatReplySpeculatorStats> {
    let (num_decode_tokens, num_decode_forward_passes) = stats
        .iter()
        .filter_map(|stats| stats.speculator_stats.as_ref())
        .fold((0.0, 0_u32), |(tokens, passes), stats| {
            (
                tokens + stats.tokens_per_forward_pass * f64::from(stats.num_decode_forward_passes),
                passes + stats.num_decode_forward_passes,
            )
        });

    (num_decode_forward_passes > 0).then(|| ChatReplySpeculatorStats {
        tokens_per_forward_pass: num_decode_tokens / f64::from(num_decode_forward_passes),
        num_decode_forward_passes,
    })
}

fn aggregate_generate_rate(stats: &[&ChatReplyStats]) -> Option<f64> {
    if let [stats] = stats {
        return stats.generate_tokens_per_second;
    }

    let (token_intervals, duration) = stats.iter().try_fold((0_u64, 0.0), |(token_intervals, duration), stats| {
        let tokens = stats.tokens_count_output?;
        if tokens < 2 {
            return Some((token_intervals, duration));
        }
        let generate_rate = stats.generate_tokens_per_second?;
        if !generate_rate.is_finite() || generate_rate <= 0.0 {
            return None;
        }
        let intervals = u64::from(tokens - 1);
        Some((token_intervals + intervals, duration + intervals as f64 / generate_rate))
    })?;
    (token_intervals > 0 && duration > 0.0).then_some(token_intervals as f64 / duration)
}

fn aggregate_prefill_rate(stats: &[&ChatReplyStats]) -> Option<f64> {
    if let [stats] = stats {
        return stats.prefill_tokens_per_second;
    }

    let (tokens, duration) = stats.iter().try_fold((0_u64, 0.0), |(tokens, duration), stats| {
        let input_tokens = stats.tokens_count_input?;
        if input_tokens == 0 {
            return Some((tokens, duration));
        }
        let prefill_rate = stats.prefill_tokens_per_second?;
        if !prefill_rate.is_finite() || prefill_rate <= 0.0 {
            return None;
        }
        Some((tokens + u64::from(input_tokens), duration + f64::from(input_tokens) / prefill_rate))
    })?;
    (tokens > 0 && duration > 0.0).then_some(tokens as f64 / duration)
}

fn sum_optional_u32(
    stats: &[&ChatReplyStats],
    value: impl Fn(&ChatReplyStats) -> Option<u32>,
) -> Option<u32> {
    stats.iter().try_fold(0_u32, |sum, stats| sum.checked_add(value(stats)?))
}

fn aggregate_input_energy(stats: &[&ChatReplyStats]) -> Option<ReplyEnergy> {
    let mut phases = Vec::with_capacity(stats.len());
    for stats in stats {
        phases.push(stats.input_energy.as_ref()?);
    }
    aggregate_energy(phases)
}

fn aggregate_output_energy(stats: &[&ChatReplyStats]) -> Option<ReplyEnergy> {
    let mut phases = Vec::with_capacity(stats.len());
    for stats in stats {
        let tokens = stats.tokens_count_output?;
        if tokens == 0 {
            continue;
        }
        phases.push(stats.output_energy.as_ref()?);
    }
    aggregate_energy(phases)
}

fn aggregate_energy<'a>(energy: impl IntoIterator<Item = &'a ReplyEnergy>) -> Option<ReplyEnergy> {
    energy.into_iter().cloned().reduce(|total, energy| total + energy)
}

fn find_tools_definitions(messages: &mut [ChatMessage]) -> Option<&mut Vec<ToolNamespace>> {
    messages.iter_mut().filter(|msg| msg.role == ChatRole::Developer {}).find_map(|msg| {
        msg.content.iter_mut().find_map(|content| match content {
            ChatContentBlock::Tools {
                namespaces,
            } => Some(namespaces),
            _ => None,
        })
    })
}

fn merge_registered_tools(
    messages: &mut Vec<ChatMessage>,
    namespaces: Vec<ToolNamespace>,
) {
    if let Some(existing) = find_tools_definitions(messages) {
        merge_tool_namespaces(existing, namespaces);
        return;
    }

    if let Some(developer_message) = messages.iter_mut().find(|message| message.role == ChatRole::Developer {}) {
        developer_message.content.push(ChatContentBlock::Tools {
            namespaces,
        });
        return;
    }

    let position = messages.iter().position(|message| message.role == ChatRole::System {});
    let tools_message = ChatMessage::developer().with_tool_namespaces(namespaces);
    messages.insert(position.map(|position| position + 1).unwrap_or(0), tools_message);
}

fn panic_message(payload: &(dyn std::any::Any + Send)) -> &str {
    payload
        .downcast_ref::<&str>()
        .copied()
        .or_else(|| payload.downcast_ref::<String>().map(String::as_str))
        .unwrap_or("unknown panic")
}

fn retain_first_tool_call(message: &mut ChatMessage) {
    let mut tool_call_seen = false;
    message.content.retain(|block| match block {
        ChatContentBlock::ToolCall {
            ..
        }
        | ChatContentBlock::ToolCallCandidate {
            ..
        } => !std::mem::replace(&mut tool_call_seen, true),
        _ => true,
    });
}

fn remove_owned_tools(
    namespaces: &mut Vec<ToolNamespace>,
    owned: &[ToolNamespace],
) {
    for namespace in namespaces.iter_mut() {
        let Some(owned_namespace) = owned.iter().find(|owned_ns| owned_ns.name == namespace.name) else {
            continue;
        };
        namespace.tools.retain(|tool| {
            let ToolDescription::Function {
                tool_function,
            } = tool;
            !owned_namespace.tools.iter().any(|owned_tool| {
                let ToolDescription::Function {
                    tool_function: owned_function,
                } = owned_tool;
                owned_function.name == tool_function.name
            })
        });
    }
    namespaces.retain(|namespace| !namespace.tools.is_empty());
}

fn merge_tool_namespaces(
    existing: &mut Vec<ToolNamespace>,
    registered: Vec<ToolNamespace>,
) {
    for namespace in registered {
        let Some(target) = existing.iter_mut().find(|existing_ns| existing_ns.name == namespace.name) else {
            existing.push(namespace);
            continue;
        };
        for tool in namespace.tools {
            let ToolDescription::Function {
                tool_function,
            } = &tool;
            let existing = target.tools.iter_mut().find(|existing_tool| {
                let ToolDescription::Function {
                    tool_function: existing_function,
                } = existing_tool;
                existing_function.name == tool_function.name
            });
            if let Some(existing) = existing {
                *existing = tool;
            } else {
                target.tools.push(tool);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::{
        convert::Infallible,
        pin::Pin,
        sync::atomic::{AtomicUsize, Ordering},
        time::Duration,
    };

    use shoji::traits::backend::{Error, Instance as BackendInstance, InstanceStream, NoMetricsStream, State};
    use tokio::sync::Notify;

    use super::*;

    struct EmptyState;
    impl State for EmptyState {}

    struct ToolsThenAnswer {
        rounds: usize,
        continue_answer: Option<Arc<Notify>>,
    }

    impl BackendInstance for ToolsThenAnswer {
        type StreamConfig = ChatReplyConfig;
        type StreamInput = Vec<ChatMessage>;
        type StreamOutput = BackendOutput;
        type StreamMetrics = Option<Infallible>;

        fn state(&self) -> Pin<Box<dyn Future<Output = Result<Box<dyn State>, Error>> + Send + '_>> {
            Box::pin(async { Ok(Box::new(EmptyState) as Box<dyn State>) })
        }

        fn stream<'a>(
            &'a self,
            input: &'a Self::StreamInput,
            _state: &'a mut dyn State,
            _config: Self::StreamConfig,
            _cancel_token: CancellationToken,
        ) -> Pin<Box<dyn InstanceStream<Item = Result<BackendOutput, Error>, Metrics = Self::StreamMetrics> + Send + 'a>>
        {
            Box::pin(NoMetricsStream::new(futures::stream::once(async move {
                let completed_rounds = input.iter().map(|message| message.tool_call_results().len()).sum::<usize>();
                if completed_rounds >= self.rounds {
                    if let Some(continue_answer) = &self.continue_answer {
                        continue_answer.notified().await;
                    }
                    Ok(BackendOutput {
                        text: Some("Answer".to_string()),
                        finish_reason: Some(ChatReplyFinishReason::Stop),
                        ..Default::default()
                    })
                } else {
                    Ok(BackendOutput {
                        tool_calls: vec![ToolCallState::Finished(ToolCall {
                            identifier: Some(format!("call-{}", completed_rounds + 1)),
                            name: "clock".to_string(),
                            arguments: serde_json::json!({}).into(),
                        })],
                        finish_reason: Some(ChatReplyFinishReason::ToolCalls),
                        ..Default::default()
                    })
                }
            })))
        }

        fn peak_memory_usage(&self) -> Option<usize> {
            None
        }
    }

    /// Answers with text unless the input holds a message with the text "broken"; then it fails before any output.
    struct FailsOnBrokenMessage;

    impl BackendInstance for FailsOnBrokenMessage {
        type StreamConfig = ChatReplyConfig;
        type StreamInput = Vec<ChatMessage>;
        type StreamOutput = BackendOutput;
        type StreamMetrics = Option<Infallible>;

        fn state(&self) -> Pin<Box<dyn Future<Output = Result<Box<dyn State>, Error>> + Send + '_>> {
            Box::pin(async { Ok(Box::new(EmptyState) as Box<dyn State>) })
        }

        fn stream<'a>(
            &'a self,
            input: &'a Self::StreamInput,
            _state: &'a mut dyn State,
            _config: Self::StreamConfig,
            _cancel_token: CancellationToken,
        ) -> Pin<Box<dyn InstanceStream<Item = Result<BackendOutput, Error>, Metrics = Self::StreamMetrics> + Send + 'a>>
        {
            Box::pin(NoMetricsStream::new(futures::stream::once(async move {
                if input.iter().any(|message| message.text().as_deref() == Some("broken")) {
                    return Err("broken input".into());
                }
                Ok(BackendOutput {
                    text: Some("Answer".to_string()),
                    finish_reason: Some(ChatReplyFinishReason::Stop),
                    ..Default::default()
                })
            })))
        }

        fn peak_memory_usage(&self) -> Option<usize> {
            None
        }
    }

    async fn tool_session(
        rounds: usize,
        continue_answer: Option<Arc<Notify>>,
    ) -> ChatSession {
        clock_session(Arc::new(ToolsThenAnswer {
            rounds,
            continue_answer,
        }))
        .await
    }

    async fn clock_session(instance: Arc<dyn shoji::traits::backend::chat_message::Instance>) -> ChatSession {
        let instance = message::Session::with_instance(instance).await.unwrap();
        let mut session = ChatSession {
            instance: Arc::new(Mutex::new(Instance::Message(instance))),
            state: Arc::new(Mutex::new(ChatSessionState::Idle)),
            messages: Arc::new(Mutex::new(Vec::new())),
            tool_registry: Some(Arc::new(Mutex::new(ToolRegistry::new()))),
        };
        session
            .add_tool(ToolDescriptor::new(
                "clock".to_string(),
                "Return the time".to_string(),
                None,
                None,
                Box::new(|_| Box::new(async { Ok(serde_json::json!("noon").into()) })),
            ))
            .await
            .unwrap();
        session
    }

    #[tokio::test]
    async fn tool_results_arrive_before_the_next_answer_and_enter_history_once() {
        let continue_answer = Arc::new(Notify::new());
        let session = tool_session(1, Some(continue_answer.clone())).await;
        let stream = session
            .reply_with_stream(vec![ChatMessage::user().with_text("Time?".to_string())], ChatReplyConfig::default())
            .await;
        assert!(matches!(stream.next().await, Some(ChatSessionStreamChunk::Replies { .. })));
        let event = tokio::time::timeout(Duration::from_secs(1), stream.next()).await.unwrap().unwrap();
        let ChatSessionStreamChunk::ToolResults {
            messages,
        } = event
        else {
            panic!("Expected tool results before the paused answer");
        };
        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].tool_call_results()[0].0.as_deref(), Some("call-1"));
        let results_count =
            |messages: Vec<ChatMessage>| messages.iter().map(|m| m.tool_call_results().len()).sum::<usize>();
        assert_eq!(results_count(session.messages().await), 1);

        continue_answer.notify_one();
        assert!(
            matches!(stream.next().await, Some(ChatSessionStreamChunk::Replies { replies }) if replies[0].message.text().as_deref() == Some("Answer"))
        );
        assert!(stream.next().await.is_none());
        assert_eq!(results_count(session.messages().await), 1);
    }

    #[tokio::test]
    async fn automatic_tool_turns_are_unlimited_by_default() {
        let session = tool_session(12, None).await;
        let replies = tokio::time::timeout(
            Duration::from_secs(1),
            session.reply(vec![ChatMessage::user().with_text("Time?".to_string())], ChatReplyConfig::default()),
        )
        .await
        .unwrap()
        .unwrap();
        assert_eq!(replies[0].message.text().as_deref(), Some("Answer"));
        assert_eq!(session.messages().await.iter().map(|message| message.tool_call_results().len()).sum::<usize>(), 12);
        assert_eq!(session.state().await, ChatSessionState::Idle);
    }

    #[tokio::test]
    async fn explicit_tool_turn_limits_stop_at_the_requested_round() {
        for limit in [0, 3, 12] {
            let session = tool_session(13, None).await;
            let error = tokio::time::timeout(
                Duration::from_secs(1),
                session.reply(
                    vec![ChatMessage::user().with_text("Time?".to_string())],
                    ChatReplyConfig::default().with_tool_turn_limit(Some(limit)),
                ),
            )
            .await
            .unwrap()
            .unwrap_err();
            assert!(matches!(error, ChatSessionError::ToolTurnLimitExceeded { limit: actual } if actual == limit));
            assert_eq!(
                session.messages().await.iter().map(|message| message.tool_call_results().len()).sum::<usize>(),
                limit as usize
            );
            assert_eq!(session.state().await, ChatSessionState::Idle);
        }
    }

    #[tokio::test]
    async fn an_unlimited_tool_loop_can_be_cancelled_during_a_tool() {
        let mut session = tool_session(usize::MAX, None).await;
        let tool_started = Arc::new(Notify::new());
        let calls = Arc::new(AtomicUsize::new(0));
        session
            .add_tool(ToolDescriptor::new(
                "clock".to_string(),
                "Return the time".to_string(),
                None,
                None,
                Box::new({
                    let calls = calls.clone();
                    let tool_started = tool_started.clone();
                    move |_| {
                        let calls = calls.clone();
                        let tool_started = tool_started.clone();
                        Box::new(async move {
                            if calls.fetch_add(1, Ordering::SeqCst) == 12 {
                                tool_started.notify_one();
                                std::future::pending::<()>().await;
                            }
                            Ok(serde_json::json!("noon").into())
                        })
                    }
                }),
            ))
            .await
            .unwrap();
        let stream = session
            .reply_with_stream(vec![ChatMessage::user().with_text("Time?".to_string())], ChatReplyConfig::default())
            .await;

        tokio::time::timeout(Duration::from_secs(1), tool_started.notified()).await.unwrap();
        stream.cancel_token().cancel();
        tokio::time::timeout(Duration::from_secs(1), async {
            while let Some(chunk) = stream.next().await {
                assert!(!matches!(chunk, ChatSessionStreamChunk::Error { .. }));
            }
        })
        .await
        .unwrap();

        assert_eq!(calls.load(Ordering::SeqCst), 13);
        assert_eq!(session.state().await, ChatSessionState::Idle);
        let messages = session.messages().await;
        assert_eq!(messages.iter().map(|message| message.tool_call_results().len()).sum::<usize>(), 12);
        assert_eq!(messages.last().unwrap().role, ChatRole::Tool {});
    }

    /// Runs one turn until its stream ends, so the session is idle again, and returns the last reply text or the error.
    async fn finished_turn(
        session: &ChatSession,
        text: &str,
    ) -> Result<Option<String>, ChatSessionError> {
        let stream = session
            .reply_with_stream(vec![ChatMessage::user().with_text(text.to_string())], ChatReplyConfig::default())
            .await;
        let mut result = Ok(None);
        while let Some(chunk) = stream.next().await {
            match chunk {
                ChatSessionStreamChunk::Replies {
                    replies,
                } => result = Ok(replies[0].message.text()),
                ChatSessionStreamChunk::Error {
                    error,
                } => result = Err(error),
                ChatSessionStreamChunk::ToolResults {
                    ..
                } => {},
            }
        }
        result
    }

    #[tokio::test]
    async fn a_turn_that_fails_before_replying_leaves_the_history_unchanged() {
        let session = clock_session(Arc::new(FailsOnBrokenMessage)).await;

        // the registered tools insert their message at the start of a history without one
        let error = finished_turn(&session, "broken").await.unwrap_err();
        assert!(error.to_string().contains("broken input"));
        assert!(session.messages().await.is_empty());

        assert_eq!(finished_turn(&session, "Hello").await.unwrap().as_deref(), Some("Answer"));
        let history = session.messages().await;
        assert_eq!(history.len(), 3);

        assert!(finished_turn(&session, "broken").await.is_err());
        assert_eq!(session.messages().await, history);

        assert_eq!(finished_turn(&session, "Again").await.unwrap().as_deref(), Some("Answer"));
        assert_eq!(session.messages().await.len(), 5);
    }

    #[test]
    fn normalize_tool_call_arguments_canonicalizes_and_unwraps_string_encoding() {
        let object = normalize_tool_call_arguments(Value {
            json: "{ \"path\": \"/tmp/a\" }".to_string(),
        });
        assert_eq!(object.json, r#"{"path":"/tmp/a"}"#);

        let double_encoded = normalize_tool_call_arguments(Value {
            json: serde_json::Value::String("{ \"path\": \"/tmp/a\" }".to_string()).to_string(),
        });
        assert_eq!(double_encoded.json, r#"{"path":"/tmp/a"}"#);

        let plain_string = normalize_tool_call_arguments(Value {
            json: serde_json::Value::String("not json at all".to_string()).to_string(),
        });
        assert_eq!(plain_string.json, r#"{"__uzu_unparsed_arguments":"not json at all"}"#);

        let invalid = normalize_tool_call_arguments(Value {
            json: "{oops".to_string(),
        });
        assert_eq!(invalid.json, r#"{"__uzu_unparsed_arguments":"{oops"}"#);

        // string-encoded object with bare quotes inside its string values
        let bare_quotes = normalize_tool_call_arguments(Value {
            json: concat!("\"{ \\\"content\\\": \\\"called ", "\"The Square Mile\" home\n", "\\\" }\"").to_string(),
        });
        assert_eq!(bare_quotes.json, r#"{"content":"called \"The Square Mile\" home\n"}"#);

        // string-encoded object with an invalid JSON escape (the model meant a literal backslash)
        let invalid_escape = normalize_tool_call_arguments(Value {
            json: r#""{ \"command\": \"grep -c 'a\|b'\" }""#.to_string(),
        });
        assert_eq!(invalid_escape.json, r#"{"command":"grep -c 'a\\|b'"}"#);

        // string-encoded object with raw newlines inside its string values
        let with_newlines = normalize_tool_call_arguments(Value {
            json: serde_json::Value::String("{ \"content\": \"line one\nline two\" }".to_string()).to_string(),
        });
        assert_eq!(with_newlines.json, r#"{"content":"line one\nline two"}"#);

        // the outer document itself may carry raw control characters inside the string literal
        let raw_outer = normalize_tool_call_arguments(Value {
            json: "{ \"content\": \"line one\nline two\" }".to_string(),
        });
        assert_eq!(raw_outer.json, r#"{"content":"line one\nline two"}"#);

        // ... including when string-encoded on top of that
        let raw_outer_string_encoded = normalize_tool_call_arguments(Value {
            json: "\"{ \\\"content\\\": \\\"a\nb\\\" }\"".to_string(),
        });
        assert_eq!(raw_outer_string_encoded.json, r#"{"content":"a\nb"}"#);
    }
}
