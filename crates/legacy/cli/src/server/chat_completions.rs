use std::{collections::HashMap, pin::Pin, str::FromStr, sync::Arc};

use rocket::{
    Request, State,
    data::{ByteUnit, Data},
    futures::Stream,
    http::{ContentType, Status},
    post,
    response::{
        Responder, status,
        stream::{ByteStream, Event, EventStream},
    },
    serde::json::Json,
};
use serde::{Deserialize, Serialize};
use tokio::sync::{Mutex, mpsc};
use tokio_stream::wrappers::UnboundedReceiverStream;
use tracing::Instrument;
use uzu::{
    session::chat::{ChatSession, ChatSessionError, ChatSessionStream, ChatSessionStreamChunk, UNPARSED_ARGUMENTS_KEY},
    types::{
        basic::{BackendError, Grammar, ReasoningEffort, SamplingMethod, SamplingPolicy, SamplingSeed},
        session::chat::{
            ChatContentBlock, ChatMessage, ChatReplyConfig, ChatReplyFinishReason, ChatReplyStats, ChatRole,
        },
    },
};

use crate::{
    common::thinking::ThinkingSupport,
    server::{
        ServerState,
        auth::Authorized,
        defaults::ServerDefaults,
        stop::StopWatcher,
        chat_tool_calls::{
            OaiTool, OaiToolCall, ToolCallStreamer, ToolParameterTypes, backfill_tool_result_names, choose_tools,
            coerce_tool_call, insert_tools_message, oai_tool_call, parse_parameter_text, reply_tool_calls,
            to_tool_call, tool_call_result_block, tool_parameter_types, withhold_stream_text,
        },
        content_part::{OaiContentPart, deserialize_message_content},
        error::{OaiError, OaiErrorResponse, strip_backend_prefixes},
        request_info::RequestInfo,
        request_log::RequestLog,
    },
};

pub struct ChatState {
    pub session: Arc<Mutex<ChatSession>>,
    pub thinking_support: ThinkingSupport,
    pub prefix_cache: bool,
    pub defaults: ServerDefaults,
}

#[derive(Deserialize, Clone)]
pub struct OaiMessage {
    pub role: String,
    #[serde(default, deserialize_with = "deserialize_message_content")]
    pub content: Vec<OaiContentPart>,
    // vLLM-style reasoning channel.
    #[serde(default)]
    pub reasoning_content: Option<String>,
    #[serde(default)]
    pub tool_calls: Option<Vec<OaiToolCall>>,
    #[serde(default)]
    pub tool_call_id: Option<String>,
}

impl OaiMessage {
    fn text(&self) -> String {
        self.content
            .iter()
            .filter_map(|part| match part {
                OaiContentPart::Text(text) => Some(text.as_str()),
                OaiContentPart::Image(_) => None,
            })
            .collect()
    }

    fn has_image(&self) -> bool {
        self.content.iter().any(|part| matches!(part, OaiContentPart::Image(_)))
    }
}

#[derive(Serialize, Clone)]
pub struct OaiReplyMessage {
    pub role: String,
    pub content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<OaiToolCall>>,
}

#[derive(Deserialize)]
pub struct ChatCompletionRequest {
    pub messages: Vec<OaiMessage>,
    #[serde(default)]
    pub stream: Option<bool>,
    #[serde(default, alias = "n_predict")]
    pub max_tokens: Option<u32>,
    #[serde(default)]
    pub max_completion_tokens: Option<u32>,
    #[serde(default)]
    pub temperature: Option<f64>,
    #[serde(default)]
    pub top_p: Option<f64>,
    #[serde(default)]
    pub top_k: Option<i64>,
    #[serde(default)]
    pub min_p: Option<f64>,
    /// llama.cpp name `repeat_penalty`; vLLM name `repetition_penalty`.
    #[serde(default, alias = "repetition_penalty")]
    pub repeat_penalty: Option<f64>,
    #[serde(default)]
    pub repeat_last_n: Option<i64>,
    /// A string or an array of strings that end generation (not included in the output).
    #[serde(default)]
    pub stop: Option<serde_json::Value>,
    // Accepted so clients can send them; only rejected when the server runs in strict mode.
    #[serde(default)]
    pub presence_penalty: Option<f64>,
    #[serde(default)]
    pub frequency_penalty: Option<f64>,
    #[serde(default)]
    pub logit_bias: Option<serde_json::Value>,
    #[serde(default)]
    pub n: Option<u32>,
    #[serde(default)]
    pub seed: Option<i64>,
    // Raw value (not typed) so a bad response_format is our 400, not Rocket's 422.
    #[serde(default)]
    pub response_format: Option<serde_json::Value>,
    #[serde(default)]
    pub tools: Option<Vec<OaiTool>>,
    // Raw value like response_format: a bad tool_choice is our 400, not Rocket's 422.
    #[serde(default)]
    pub tool_choice: Option<serde_json::Value>,
    // Raw value like response_format: a bad reasoning_effort is our 400, not Rocket's 422.
    #[serde(default)]
    pub reasoning_effort: Option<serde_json::Value>,
    // vLLM-style thinking switch. Raw values like reasoning_effort: malformed ones are our 400.
    #[serde(default)]
    pub enable_thinking: Option<serde_json::Value>,
    // vLLM-style container; only its enable_thinking key is honored, other keys are ignored.
    #[serde(default)]
    pub chat_template_kwargs: Option<serde_json::Value>,
    #[serde(default)]
    #[allow(dead_code)]
    pub model: Option<String>,
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ResponseFormat {
    Text,
    JsonObject,
    JsonSchema {
        json_schema: JsonSchemaFormat,
    },
}

#[derive(Deserialize)]
pub struct JsonSchemaFormat {
    pub schema: serde_json::Value,
}

#[derive(Serialize, Clone)]
pub struct ChatCompletionChoice {
    pub index: u32,
    pub message: OaiReplyMessage,
    pub finish_reason: String,
}

#[derive(Serialize, Clone)]
pub struct ChatCompletionPromptTokensDetails {
    pub cached_tokens: u32,
}

#[derive(Serialize, Clone, Default)]
pub struct ChatCompletionUsage {
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub total_tokens: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_tokens_details: Option<ChatCompletionPromptTokensDetails>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub spec_verify_ct: Option<u32>,
}

#[derive(Serialize, Clone)]
pub struct ChatCompletionResponse {
    pub id: String,
    pub object: String,
    pub created: i64,
    pub model: String,
    pub choices: Vec<ChatCompletionChoice>,
    pub usage: ChatCompletionUsage,
}

#[derive(Serialize, Default)]
struct StreamDelta {
    #[serde(skip_serializing_if = "Option::is_none")]
    role: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning_content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_calls: Option<Vec<OaiToolCall>>,
}

#[derive(Serialize)]
struct StreamChoice {
    index: u32,
    delta: StreamDelta,
    finish_reason: Option<String>,
}

#[derive(Serialize)]
struct ChatCompletionChunk {
    id: String,
    object: String,
    created: i64,
    model: String,
    choices: Vec<StreamChoice>,
    #[serde(skip_serializing_if = "Option::is_none")]
    usage: Option<ChatCompletionUsage>,
}

pub enum ChatCompletionResult {
    // The single JSON body arrives as a stream: Rocket only surfaces a client
    // disconnect by dropping the body stream, which is the blocking path's one
    // signal to cancel a generation nobody is waiting for.
    Json(Status, ByteStream<Pin<Box<dyn Stream<Item = Vec<u8>> + Send>>>),
    Stream(EventStream<Pin<Box<dyn Stream<Item = Event> + Send>>>),
    Error(status::Custom<Json<OaiErrorResponse>>),
}

impl<'r> Responder<'r, 'r> for ChatCompletionResult {
    fn respond_to(
        self,
        request: &'r Request<'_>,
    ) -> rocket::response::Result<'r> {
        match self {
            ChatCompletionResult::Json(status, body) => {
                let mut response = (ContentType::JSON, body).respond_to(request)?;
                response.set_status(status);
                Ok(response)
            },
            ChatCompletionResult::Stream(stream) => stream.respond_to(request),
            ChatCompletionResult::Error(error) => error.respond_to(request),
        }
    }
}

fn to_chat_messages(messages: &[OaiMessage]) -> Vec<ChatMessage> {
    merge_adjacent_system_messages(messages.iter().map(to_chat_message))
}

fn to_chat_message(message: &OaiMessage) -> ChatMessage {
    let mut chat_message = ChatMessage::for_role(to_chat_role(&message.role));
    // Block order matches how the session stores generated replies
    // (reasoning, then text, then tool calls) so a client that echoes
    // reasoning back keeps the message prefix intact.
    if let Some(reasoning) = message.reasoning_content.as_ref().filter(|reasoning| !reasoning.is_empty()) {
        chat_message = chat_message.with_reasoning(reasoning.clone());
    }
    if let Some(identifier) = &message.tool_call_id {
        let result = tool_call_result_block(identifier, message.text());
        chat_message = chat_message.with_block(result);
    } else {
        for part in &message.content {
            chat_message = match part {
                OaiContentPart::Text(text) if text.is_empty() => chat_message,
                OaiContentPart::Text(text) => chat_message.with_text(text.clone()),
                OaiContentPart::Image(bytes) => chat_message.with_block(ChatContentBlock::Image {
                    bytes: bytes.clone(),
                }),
            };
        }
    }
    for tool_call in message.tool_calls.iter().flatten() {
        chat_message = chat_message.with_tool_call(to_tool_call(tool_call));
    }
    chat_message
}

// OpenAI clients send their instructions as `developer` (the system role of o1 and
// newer; OpenAI treats it as system for other models). The engine's developer slot
// carries only the tool declarations (see insert_tools_message), so client
// instructions go to the system message.
fn to_chat_role(role: &str) -> ChatRole {
    match ChatRole::from_str(role).unwrap_or(ChatRole::User {}) {
        ChatRole::Developer {} => ChatRole::System {},
        role => role,
    }
}

// A client may send both system and developer instructions, but templates reject two
// system messages in a row. Their texts join into one block: with two, templates get a
// list instead of a string and Harmony concatenates them without a separator.
fn merge_adjacent_system_messages(messages: impl Iterator<Item = ChatMessage>) -> Vec<ChatMessage> {
    let mut merged: Vec<ChatMessage> = Vec::new();
    for message in messages {
        match merged.last_mut() {
            Some(previous) if previous.role == ChatRole::System {} && message.role == ChatRole::System {} => {
                append_system_content(previous, message.content);
            },
            _ => merged.push(message),
        }
    }
    merged
}

fn append_system_content(
    message: &mut ChatMessage,
    content: Vec<ChatContentBlock>,
) {
    for block in content {
        let existing_text = message.content.iter_mut().find_map(|block| match block {
            ChatContentBlock::Text {
                value,
            } => Some(value),
            _ => None,
        });
        match (block, existing_text) {
            (
                ChatContentBlock::Text {
                    value,
                },
                Some(existing_text),
            ) => {
                existing_text.push_str("\n\n");
                existing_text.push_str(&value);
            },
            (block, _) => message.content.push(block),
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum MessageBuildError {
    ToolChoice(String),
    ReasoningEffort(String),
    EnableThinking(String),
    ChatTemplateKwargs(String),
    Content(String),
}

impl MessageBuildError {
    fn param(&self) -> &'static str {
        match self {
            Self::ToolChoice(_) => "tool_choice",
            Self::ReasoningEffort(_) => "reasoning_effort",
            Self::EnableThinking(_) => "enable_thinking",
            Self::ChatTemplateKwargs(_) => "chat_template_kwargs",
            Self::Content(_) => "messages",
        }
    }

    fn code(&self) -> &'static str {
        match self {
            Self::ToolChoice(_) => "invalid_tool_choice",
            Self::ReasoningEffort(_) => "invalid_reasoning_effort",
            Self::EnableThinking(_) => "invalid_enable_thinking",
            Self::ChatTemplateKwargs(_) => "invalid_chat_template_kwargs",
            Self::Content(_) => "invalid_content",
        }
    }

    fn into_detail(self) -> String {
        match self {
            Self::ToolChoice(detail)
            | Self::ReasoningEffort(detail)
            | Self::EnableThinking(detail)
            | Self::ChatTemplateKwargs(detail)
            | Self::Content(detail) => detail,
        }
    }
}

fn parse_reasoning_effort(request: &ChatCompletionRequest) -> Result<Option<ReasoningEffort>, String> {
    let Some(value) = &request.reasoning_effort else {
        return Ok(None);
    };
    let raw = value.as_str().ok_or_else(|| "reasoning_effort must be a string".to_string())?;
    ReasoningEffort::from_str(raw).map(Some)
}

fn parse_enable_thinking(request: &ChatCompletionRequest) -> Result<Option<bool>, MessageBuildError> {
    let top_level = request
        .enable_thinking
        .as_ref()
        .map(|value| {
            value
                .as_bool()
                .ok_or_else(|| MessageBuildError::EnableThinking("enable_thinking must be a boolean".to_string()))
        })
        .transpose()?;
    let template_kwarg = request
        .chat_template_kwargs
        .as_ref()
        .map(|value| {
            let object = value.as_object().ok_or_else(|| {
                MessageBuildError::ChatTemplateKwargs("chat_template_kwargs must be an object".to_string())
            })?;
            object
                .get("enable_thinking")
                .filter(|value| !value.is_null())
                .map(|value| {
                    value.as_bool().ok_or_else(|| {
                        MessageBuildError::EnableThinking(
                            "chat_template_kwargs.enable_thinking must be a boolean".to_string(),
                        )
                    })
                })
                .transpose()
        })
        .transpose()?
        .flatten();
    match (top_level, template_kwarg) {
        (Some(top_level), Some(template_kwarg)) if top_level != template_kwarg => {
            Err(MessageBuildError::EnableThinking(
                "enable_thinking and chat_template_kwargs.enable_thinking disagree".to_string(),
            ))
        },
        (top_level, template_kwarg) => Ok(top_level.or(template_kwarg)),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ReasoningSource {
    ReasoningEffort,
    EnableThinking,
}

impl ReasoningSource {
    fn error(
        self,
        detail: String,
    ) -> MessageBuildError {
        match self {
            Self::ReasoningEffort => MessageBuildError::ReasoningEffort(detail),
            Self::EnableThinking => MessageBuildError::EnableThinking(detail),
        }
    }
}

fn requested_reasoning_effort(
    request: &ChatCompletionRequest
) -> Result<Option<(ReasoningEffort, ReasoningSource)>, MessageBuildError> {
    let explicit = parse_reasoning_effort(request).map_err(MessageBuildError::ReasoningEffort)?;
    let enable = parse_enable_thinking(request)?;
    match (explicit, enable) {
        (Some(effort), Some(enable)) if (effort == ReasoningEffort::Disabled) == enable => {
            Err(MessageBuildError::ReasoningEffort(format!(
                "reasoning_effort {effort} conflicts with enable_thinking {enable}"
            )))
        },
        (Some(effort), _) => Ok(Some((effort, ReasoningSource::ReasoningEffort))),
        (None, Some(enable)) => {
            let toggled = if enable {
                ReasoningEffort::Default
            } else {
                ReasoningEffort::Disabled
            };
            Ok(Some((toggled, ReasoningSource::EnableThinking)))
        },
        (None, None) => Ok(None),
    }
}

pub(crate) fn build_messages(
    request: &ChatCompletionRequest,
    thinking_support: ThinkingSupport,
) -> Result<Vec<ChatMessage>, MessageBuildError> {
    let tools =
        choose_tools(request.tools.as_deref(), request.tool_choice.as_ref()).map_err(MessageBuildError::ToolChoice)?;
    if let Some(message) = request.messages.iter().find(|message| message.has_image() && message.role != "user") {
        return Err(MessageBuildError::Content(format!(
            "image_url content parts are only supported in user messages, got role: {}",
            message.role
        )));
    }

    let mut messages = to_chat_messages(&request.messages);
    if let Some((effort, source)) = requested_reasoning_effort(request)? {
        let fulfilled = thinking_support.fulfill_requested_effort(effort).map_err(|detail| source.error(detail))?;
        if let Some(effort) = fulfilled {
            // The engine reads the effort from a reasoning_effort block carried on a system
            // message. Merge into a leading system message when the client sent one:
            // templates reject two system messages in a row.
            match messages.first_mut() {
                Some(first) if first.role == (ChatRole::System {}) => {
                    *first = first.clone().with_reasoning_effort(effort);
                },
                _ => messages.insert(0, ChatMessage::system().with_reasoning_effort(effort)),
            }
        }
    }
    backfill_tool_result_names(&mut messages);
    insert_tools_message(&mut messages, &tools);
    Ok(messages)
}

#[derive(Debug, PartialEq, Eq)]
enum ResponseFormatError {
    InvalidResponseFormat(String),
    InvalidJsonSchema(String),
}

impl ResponseFormatError {
    fn message(&self) -> String {
        match self {
            ResponseFormatError::InvalidResponseFormat(detail) => {
                format!("response_format is not a recognized object: {detail}")
            },
            ResponseFormatError::InvalidJsonSchema(detail) => {
                format!("response_format.json_schema.schema is not a valid JSON Schema: {detail}")
            },
        }
    }

    fn code(&self) -> &'static str {
        match self {
            ResponseFormatError::InvalidResponseFormat(_) => "invalid_response_format",
            ResponseFormatError::InvalidJsonSchema(_) => "invalid_json_schema",
        }
    }
}

fn invalid_request_response(
    param: &str,
    code: &str,
    message: String,
) -> ChatCompletionResult {
    ChatCompletionResult::Error(status::Custom(
        Status::BadRequest,
        Json(OaiErrorResponse {
            error: OaiError {
                message,
                kind: "invalid_request_error".to_string(),
                param: Some(param.to_string()),
                code: Some(code.to_string()),
            },
        }),
    ))
}

fn json_schema_grammar(json_schema: &JsonSchemaFormat) -> Result<Grammar, ResponseFormatError> {
    jsonschema::meta::validate(&json_schema.schema)
        .map_err(|error| ResponseFormatError::InvalidJsonSchema(error.to_string()))?;
    let schema = serde_json::to_string(&json_schema.schema)
        .map_err(|error| ResponseFormatError::InvalidResponseFormat(error.to_string()))?;
    Ok(Grammar::JsonSchema {
        schema,
    })
}

/// Wrong-typed values already fail JSON extraction; out-of-range numbers would
/// otherwise reach the sampler unchecked (a huge temperature generates garbage
/// with HTTP 200).
fn validate_sampling(request: &ChatCompletionRequest) -> Result<(), (&'static str, String)> {
    if let Some(temperature) = request.temperature
        && !(0.0..=2.0).contains(&temperature)
    {
        return Err(("temperature", format!("temperature must be between 0 and 2, got {temperature}")));
    }
    if let Some(top_p) = request.top_p
        && !(top_p > 0.0 && top_p <= 1.0)
    {
        return Err(("top_p", format!("top_p must be greater than 0 and at most 1, got {top_p}")));
    }
    if let Some(top_k) = request.top_k
        && top_k < 1
    {
        return Err(("top_k", format!("top_k must be at least 1, got {top_k}")));
    }
    if let Some(min_p) = request.min_p
        && !(0.0..=1.0).contains(&min_p)
    {
        return Err(("min_p", format!("min_p must be between 0 and 1, got {min_p}")));
    }
    if let Some(penalty) = request.repeat_penalty
        && !(penalty > 0.0)
    {
        return Err(("repeat_penalty", format!("repeat_penalty must be greater than 0, got {penalty}")));
    }
    if let Some(last_n) = request.repeat_last_n
        && last_n < 0
    {
        return Err(("repeat_last_n", format!("repeat_last_n must be 0 or more, got {last_n}")));
    }
    Ok(())
}

/// Fields the engine cannot honour. Only enforced when the server runs with strict defaults.
fn validate_unsupported(request: &ChatCompletionRequest) -> Result<(), (&'static str, String)> {
    let nonzero = |value: Option<f64>| value.is_some_and(|value| value != 0.0);
    if nonzero(request.presence_penalty) {
        return Err(("presence_penalty", "presence_penalty is not supported by this engine yet".to_string()));
    }
    if nonzero(request.frequency_penalty) {
        return Err(("frequency_penalty", "frequency_penalty is not supported by this engine yet".to_string()));
    }
    if request.logit_bias.as_ref().is_some_and(|bias| bias.as_object().is_none_or(|map| !map.is_empty())) {
        return Err(("logit_bias", "logit_bias is not supported by this engine yet".to_string()));
    }
    if request.n.is_some_and(|n| n != 1) {
        return Err(("n", "only n = 1 is supported".to_string()));
    }
    Ok(())
}

/// `stop` may be a string or an array of strings.
fn parse_stop(request: &ChatCompletionRequest) -> Result<Vec<String>, String> {
    match &request.stop {
        None | Some(serde_json::Value::Null) => Ok(Vec::new()),
        Some(serde_json::Value::String(stop)) => Ok(vec![stop.clone()]),
        Some(serde_json::Value::Array(items)) => items
            .iter()
            .map(|item| item.as_str().map(str::to_string).ok_or_else(|| "stop must be a string or an array of strings".to_string()))
            .collect(),
        Some(_) => Err("stop must be a string or an array of strings".to_string()),
    }
}

const DEFAULT_REPEAT_LAST_N: i64 = 64;

#[cfg_attr(not(test), allow(dead_code))]
fn build_reply_config(request: &ChatCompletionRequest) -> Result<ChatReplyConfig, ResponseFormatError> {
    build_reply_config_with(request, &ServerDefaults::default())
}

/// Request values win over the server's flags, which win over the model's own defaults.
fn build_reply_config_with(
    request: &ChatCompletionRequest,
    defaults: &ServerDefaults,
) -> Result<ChatReplyConfig, ResponseFormatError> {
    let token_limit = request.max_completion_tokens.or(request.max_tokens).or(defaults.n_predict);
    let mut config = ChatReplyConfig::default().with_token_limit(token_limit).with_sampling_policy(defaults.sampling.clone());

    let request_sets_sampling = request.temperature.is_some()
        || request.top_p.is_some()
        || request.top_k.is_some()
        || request.min_p.is_some()
        || request.repeat_penalty.is_some()
        || request.repeat_last_n.is_some();
    if request.temperature.is_some_and(|temperature| temperature <= 0.0) {
        config = config.with_sampling_method(SamplingMethod::Greedy {});
    } else if request_sets_sampling {
        let (mut temperature, mut top_k, mut top_p, mut min_p, mut penalty, mut window) = (None, None, None, None, None, None);
        if let SamplingPolicy::Custom {
            method:
                SamplingMethod::Stochastic {
                    temperature: base_temperature,
                    top_k: base_top_k,
                    top_p: base_top_p,
                    min_p: base_min_p,
                    repetition_penalty: base_penalty,
                    suffix_repetition_length: base_window,
                },
        } = &defaults.sampling
        {
            (temperature, top_k, top_p, min_p, penalty, window) =
                (*base_temperature, *base_top_k, *base_top_p, *base_min_p, *base_penalty, *base_window);
        }
        temperature = request.temperature.or(temperature);
        top_k = request.top_k.or(top_k);
        top_p = request.top_p.or(top_p);
        min_p = request.min_p.or(min_p);
        if let Some(requested) = request.repeat_penalty {
            // llama.cpp: 1.0 means "off".
            penalty = (requested != 1.0).then_some(requested);
            window = penalty.map(|_| request.repeat_last_n.unwrap_or(window.unwrap_or(DEFAULT_REPEAT_LAST_N)));
        } else if let Some(requested_window) = request.repeat_last_n {
            window = penalty.map(|_| requested_window);
        }
        if window == Some(0) {
            (penalty, window) = (None, None);
        }
        config = config.with_sampling_method(SamplingMethod::Stochastic {
            temperature,
            top_k,
            top_p,
            min_p,
            repetition_penalty: penalty,
            suffix_repetition_length: window,
        });
    }
    if let Some(seed) = request.seed {
        config = config.with_sampling_seed(SamplingSeed::Custom {
            seed,
        });
    }

    let response_format = match &request.response_format {
        Some(value) => Some(
            serde_json::from_value::<ResponseFormat>(value.clone())
                .map_err(|error| ResponseFormatError::InvalidResponseFormat(error.to_string()))?,
        ),
        None => None,
    };

    config = match response_format {
        Some(ResponseFormat::JsonObject) => config.with_grammar(Some(Grammar::JsonAny {})),
        Some(ResponseFormat::JsonSchema {
            json_schema,
        }) => config.with_grammar(Some(json_schema_grammar(&json_schema)?)),
        Some(ResponseFormat::Text) => config,
        None => config.with_grammar(defaults.grammar.clone()),
    };

    Ok(config)
}

fn map_finish_reason(finish_reason: &ChatReplyFinishReason) -> String {
    match finish_reason {
        ChatReplyFinishReason::Stop | ChatReplyFinishReason::Cancelled => "stop",
        ChatReplyFinishReason::Length | ChatReplyFinishReason::ContextLimitReached => "length",
        ChatReplyFinishReason::ToolCalls => "tool_calls",
        ChatReplyFinishReason::Rejected => "content_filter",
    }
    .to_string()
}

fn usage_from_stats(
    stats: &ChatReplyStats,
    prefix_cache: bool,
) -> ChatCompletionUsage {
    let cached_tokens = stats.tokens_count_input_cached.unwrap_or(0);
    let prefilled_tokens = stats.tokens_count_input.unwrap_or(0);
    let prompt_tokens = prefilled_tokens + cached_tokens;
    let completion_tokens = stats.tokens_count_output.unwrap_or(0);
    ChatCompletionUsage {
        prompt_tokens,
        completion_tokens,
        total_tokens: prompt_tokens + completion_tokens,
        prompt_tokens_details: prefix_cache.then_some(ChatCompletionPromptTokensDetails {
            cached_tokens,
        }),
        spec_verify_ct: stats
            .speculator_stats
            .as_ref()
            .map(|speculator_stats| speculator_stats.num_decode_forward_passes),
    }
}

fn oai_error_body(
    status: Status,
    code: &str,
    message: &str,
) -> OaiErrorResponse {
    let kind = if status.code < 500 {
        "invalid_request_error"
    } else {
        "server_error"
    };
    OaiErrorResponse {
        error: OaiError {
            message: strip_backend_prefixes(message).to_string(),
            kind: kind.to_string(),
            param: None,
            code: Some(code.to_string()),
        },
    }
}

/// OpenAI clients compact the conversation on context_length_exceeded, so an
/// overflow must not reach them as a generic backend_error.
fn stream_error_body(error: &ChatSessionError) -> OaiErrorResponse {
    match error {
        ChatSessionError::Backend {
            error: BackendError::ContextOverflow {},
        } => {
            let mut body = oai_error_body(
                Status::BadRequest,
                "context_length_exceeded",
                "Input exceeds the context window of this model",
            );
            body.error.param = Some("messages".to_string());
            body
        },
        _ => oai_error_body(Status::BadRequest, "backend_error", &error.to_string()),
    }
}

fn send_error_body(
    sender: &mpsc::UnboundedSender<Vec<u8>>,
    body: &OaiErrorResponse,
) {
    let _ = sender.send(serde_json::to_vec(body).unwrap_or_default());
}

fn chunk_json(
    id: &str,
    model: &str,
    created: i64,
    delta: StreamDelta,
    finish_reason: Option<String>,
    usage: Option<ChatCompletionUsage>,
) -> String {
    let chunk = ChatCompletionChunk {
        id: id.to_string(),
        object: "chat.completion.chunk".to_string(),
        created,
        model: model.to_string(),
        choices: vec![StreamChoice {
            index: 0,
            delta,
            finish_reason,
        }],
        usage,
    };
    serde_json::to_string(&chunk).unwrap_or_default()
}

/// Schema coercion retypes arguments on the wire, so a client may echo `5` or
/// `[1,2]` where the session stored the text `"5"` or `"[1, 2]"` (or a JSON
/// string where the session stored the value it spells); such pairs must still
/// count as the same prefix.
fn tool_call_arguments_equivalent(
    stored: &str,
    echoed: &str,
) -> bool {
    if stored == echoed {
        return true;
    }
    match (serde_json::from_str::<serde_json::Value>(stored), serde_json::from_str::<serde_json::Value>(echoed)) {
        (Ok(stored), Ok(echoed)) => json_values_equivalent(&stored, &echoed),
        _ => false,
    }
}

fn json_values_equivalent(
    left: &serde_json::Value,
    right: &serde_json::Value,
) -> bool {
    use serde_json::Value;
    match (left, right) {
        (Value::Object(left), Value::Object(right)) => {
            left.len() == right.len()
                && left
                    .iter()
                    .all(|(key, value)| right.get(key).is_some_and(|other| json_values_equivalent(value, other)))
        },
        (Value::String(text), other) | (other, Value::String(text)) if !other.is_string() => {
            parse_parameter_text(text).is_some_and(|parsed| parsed == *other)
        },
        (left, right) => left == right,
    }
}

/// Clients may omit assistant reasoning when echoing a previous turn, keep the session's reasoning in that case.
/// Tool call identifiers are assigned per turn and never rendered into tokens, so they are excluded from the comparison.
/// All other content must match.
fn messages_have_prefix(
    messages: &[ChatMessage],
    prefix: &[ChatMessage],
) -> bool {
    prefix.len() <= messages.len()
        && prefix.iter().zip(messages).all(|(prefix_message, message)| {
            let omitted_reasoning = matches!(message.role, ChatRole::Assistant {})
                && !message.content.iter().any(|block| matches!(block, ChatContentBlock::Reasoning { .. }));
            let prefix_content = prefix_message
                .content
                .iter()
                .filter(|block| !omitted_reasoning || !matches!(block, ChatContentBlock::Reasoning { .. }));
            prefix_message.role == message.role
                && prefix_message.metadata == message.metadata
                && prefix_content.clone().count() == message.content.len()
                && prefix_content.zip(&message.content).all(|(prefix_block, block)| match (prefix_block, block) {
                    (
                        ChatContentBlock::ToolCall {
                            value: prefix_call,
                        },
                        ChatContentBlock::ToolCall {
                            value: call,
                        },
                    ) => {
                        prefix_call.name == call.name
                            && tool_call_arguments_equivalent(&prefix_call.arguments.json, &call.arguments.json)
                    },
                    _ => prefix_block == block,
                })
        })
}

/// Returns only the messages the session has not seen yet when the request
/// extends the session's current history; otherwise resets the session and
/// returns the full list. Retaining the session history also retains assistant
/// reasoning omitted by the client. Token-level reuse itself is decided inside
/// the session, which falls back to a full prefill for incompatible boundaries
/// (including truncated replies) or divergent rendered tokens.
async fn prepare_input(
    session: &ChatSession,
    mut messages: Vec<ChatMessage>,
    prefix_cache: bool,
) -> Result<Vec<ChatMessage>, uzu::session::chat::ChatSessionError> {
    if prefix_cache {
        let current = session.messages().await;
        if !current.is_empty() && messages.len() > current.len() && messages_have_prefix(&messages, &current) {
            return Ok(messages.split_off(current.len()));
        }
    }
    session.reset().await?;
    Ok(messages)
}

fn send_response(
    sender: &mpsc::UnboundedSender<Vec<u8>>,
    response: &ChatCompletionResponse,
) {
    let _ = sender.send(serde_json::to_vec(response).unwrap_or_default());
}

/// Cancels the turn and waits for it to wind down before the caller releases
/// the session lock: a request arriving right after a cancellation must not
/// catch the session mid-cleanup, where it rejects operations.
async fn cancel_and_drain(stream: &ChatSessionStream) {
    stream.cancel_token().cancel();
    while stream.next().await.is_some() {}
}

async fn run_blocking(
    session: Arc<Mutex<ChatSession>>,
    messages: Vec<ChatMessage>,
    config: ChatReplyConfig,
    id: String,
    model: String,
    created: i64,
    prefix_cache: bool,
    parameter_types: ToolParameterTypes,
    stops: Vec<String>,
    sender: mpsc::UnboundedSender<Vec<u8>>,
    log: RequestLog,
) {
    // A blocking response writes nothing until generation finishes, and Rocket
    // only discovers a vanished client through a failed socket write, which is
    // what makes it drop the body receiver that `sender.closed()` observes. A
    // periodic newline — insignificant leading whitespace for the JSON body —
    // keeps forcing that write while the request queues and generates.
    let mut keepalive = tokio::time::interval(std::time::Duration::from_secs(3));

    // Requests serialize on the single session, so a client can disconnect
    // while still queued; generating for it would block everyone behind it.
    let mut lock = std::pin::pin!(session.lock());
    let session = loop {
        tokio::select! {
            session = &mut lock => break session,
            () = sender.closed() => {
                log.fail("client disconnected");
                return;
            },
            _ = keepalive.tick() => {
                let _ = sender.send(b"\n".to_vec());
            },
        }
    };
    let input = match prepare_input(&session, messages, prefix_cache).await {
        Ok(input) => input,
        Err(error) => {
            log.fail(&error.to_string());
            send_error_body(&sender, &oai_error_body(Status::InternalServerError, "backend_error", &error.to_string()));
            return;
        },
    };

    // Drive the reply through its stream instead of ChatSession::reply, which
    // cannot be cancelled: racing each chunk against the channel closing
    // notices a disconnect mid-generation. Cancelling stops the backend at the
    // next token boundary and lets the session run its cancelled-turn cleanup.
    let stream = session.reply_with_stream(input, config).await;
    let mut final_replies = Vec::new();
    let mut stop_watcher = StopWatcher::new(stops);
    let mut stop_cancelled = false;
    loop {
        let chunk = tokio::select! {
            chunk = stream.next() => chunk,
            () = sender.closed() => {
                cancel_and_drain(&stream).await;
                log.fail("client disconnected");
                return;
            },
            _ = keepalive.tick() => {
                let _ = sender.send(b"\n".to_vec());
                continue;
            },
        };
        let Some(chunk) = chunk else {
            break;
        };
        match chunk {
            ChatSessionStreamChunk::Replies {
                replies,
            } => {
                if stop_watcher.is_active()
                    && !stop_cancelled
                    && let Some(reply) = replies.last()
                {
                    let done = reply.finish_reason.is_some();
                    let _ = stop_watcher.view(&reply.message.text().unwrap_or_default(), done);
                    if stop_watcher.hit() {
                        // Stops the backend at the next token; keep draining until the stream closes.
                        stream.cancel_token().cancel();
                        stop_cancelled = true;
                    }
                }
                final_replies = replies;
            },
            ChatSessionStreamChunk::ToolResults {
                ..
            } => {},
            ChatSessionStreamChunk::Error {
                error,
            } => {
                log.fail(&error.to_string());
                send_error_body(&sender, &stream_error_body(&error));
                return;
            },
        }
    }

    let Some(reply) = final_replies.last() else {
        log.fail("no response generated");
        send_error_body(&sender, &oai_error_body(Status::InternalServerError, "no_response", "No response generated"));
        return;
    };
    let tool_calls = reply_tool_calls(&reply.message, &parameter_types);
    // OpenAI sets content to null (not "") on tool call replies.
    let content = reply.message.text().or_else(|| tool_calls.is_none().then(String::new));
    let content = match (stop_watcher.is_active(), content) {
        (true, Some(text)) => Some(stop_watcher.view(&text, true).to_string()),
        (_, content) => content,
    };
    let mut finish_reason = reply.finish_reason.as_ref().map(map_finish_reason).unwrap_or_else(|| "stop".to_string());
    // Calls the parser could not finalize must not execute as a partial batch.
    // OpenAI has no finish reason for this; providers signal terminal errors with
    // unrecognized reasons (pi maps them to a thrown provider error), so the turn
    // fails loudly instead of stalling on an absent or incomplete tool_calls array.
    let has_unfinished_candidates =
        reply.message.content.iter().any(|block| matches!(block, ChatContentBlock::ToolCallCandidate { .. }));
    if finish_reason == "tool_calls" && (tool_calls.is_none() || has_unfinished_candidates) {
        finish_reason = "malformed_tool_call".to_string();
    }
    let wrapped_arguments =
        reply.message.tool_calls().iter().filter(|call| call.arguments.json.contains(UNPARSED_ARGUMENTS_KEY)).count();
    let mut notes = Vec::new();
    if has_unfinished_candidates {
        notes.push("model generated unfinished tool call(s)".to_string());
    }
    if wrapped_arguments > 0 {
        notes.push(format!("{wrapped_arguments} tool call(s) with unparseable arguments"));
    }
    log.finish(&finish_reason, Some(&reply.stats), notes);
    let response = ChatCompletionResponse {
        id,
        object: "chat.completion".to_string(),
        created,
        model,
        choices: vec![ChatCompletionChoice {
            index: 0,
            message: OaiReplyMessage {
                role: "assistant".to_string(),
                content,
                reasoning_content: reply.message.reasoning().filter(|reasoning| !reasoning.is_empty()),
                tool_calls,
            },
            finish_reason,
        }],
        usage: usage_from_stats(&reply.stats, prefix_cache),
    };
    send_response(&sender, &response);
}

async fn run_stream(
    session: Arc<Mutex<ChatSession>>,
    messages: Vec<ChatMessage>,
    config: ChatReplyConfig,
    id: String,
    model: String,
    created: i64,
    prefix_cache: bool,
    parameter_types: ToolParameterTypes,
    stops: Vec<String>,
    sender: mpsc::UnboundedSender<Event>,
    log: RequestLog,
) {
    // Same as the blocking path: don't start generating for a client that
    // disconnected while queued on the session.
    let session = tokio::select! {
        session = session.lock() => session,
        () = sender.closed() => {
            log.fail("client disconnected");
            return;
        },
    };
    let has_tools = messages.iter().any(|message| !message.tool_namespaces().is_empty());
    let input = match prepare_input(&session, messages, prefix_cache).await {
        Ok(input) => input,
        Err(error) => {
            log.fail(&error.to_string());
            // The SSE response is already committed as 200, so the error travels
            // as an OpenAI-style error event, the way OpenAI reports mid-stream.
            let body = oai_error_body(Status::InternalServerError, "backend_error", &error.to_string());
            let _ = sender.send(Event::data(serde_json::to_string(&body).unwrap_or_default()));
            let _ = sender.send(Event::data("[DONE]"));
            return;
        },
    };

    let _ = sender.send(Event::data(chunk_json(
        &id,
        &model,
        created,
        StreamDelta {
            role: Some("assistant".to_string()),
            ..StreamDelta::default()
        },
        None,
        None,
    )));

    let stream = session.reply_with_stream(input, config).await;
    let mut emitted = 0usize;
    let mut emitted_reasoning = 0usize;
    let mut emitted_tool_calls = 0usize;
    let mut tool_call_streamers: HashMap<usize, ToolCallStreamer> = HashMap::new();
    let mut final_text = String::new();
    let mut finish_reason = "stop".to_string();
    let mut final_stats: Option<ChatReplyStats> = None;
    let mut final_had_candidates = false;
    let mut wrapped_arguments = 0usize;
    let mut errored = false;
    let mut stop_watcher = StopWatcher::new(stops);
    let mut stop_cancelled = false;

    loop {
        // Rocket drops the SSE receiver as soon as the connection dies, so racing each chunk
        // against the channel closing notices a disconnect even while generation is still in
        // prefill and no chunk is on its way. Cancelling stops the backend at the next token
        // boundary and lets the session run its cancelled-turn history cleanup.
        let chunk = tokio::select! {
            chunk = stream.next() => chunk,
            () = sender.closed() => {
                cancel_and_drain(&stream).await;
                log.fail("client disconnected");
                return;
            },
        };
        let Some(chunk) = chunk else {
            break;
        };
        match chunk {
            ChatSessionStreamChunk::Replies {
                replies,
            } => {
                let Some(reply) = replies.last() else {
                    continue;
                };
                let reasoning = reply.message.reasoning().unwrap_or_default();
                let reasoning_start = (emitted_reasoning..=reasoning.len())
                    .find(|&index| reasoning.is_char_boundary(index))
                    .unwrap_or(reasoning.len());
                if reasoning.len() > reasoning_start {
                    let delta = reasoning[reasoning_start..].to_string();
                    emitted_reasoning = reasoning.len();
                    let sent = sender.send(Event::data(chunk_json(
                        &id,
                        &model,
                        created,
                        StreamDelta {
                            reasoning_content: Some(delta),
                            ..StreamDelta::default()
                        },
                        None,
                        None,
                    )));
                    if sent.is_err() {
                        cancel_and_drain(&stream).await;
                        log.fail("client disconnected");
                        return;
                    }
                }
                let full_text = reply.message.text().unwrap_or_default();
                let text = if stop_watcher.is_active() {
                    let visible = stop_watcher.view(&full_text, reply.finish_reason.is_some()).to_string();
                    if stop_watcher.hit() && !stop_cancelled {
                        // Stops the backend at the next token; the loop keeps draining until it closes.
                        stream.cancel_token().cancel();
                        stop_cancelled = true;
                    }
                    visible
                } else {
                    full_text
                };
                let start = (emitted..=text.len()).find(|&index| text.is_char_boundary(index)).unwrap_or(text.len());
                if !withhold_stream_text(has_tools, &text) && text.len() > start {
                    let delta = text[start..].to_string();
                    emitted = text.len();
                    let sent = sender.send(Event::data(chunk_json(
                        &id,
                        &model,
                        created,
                        StreamDelta {
                            content: Some(delta),
                            ..StreamDelta::default()
                        },
                        None,
                        None,
                    )));
                    if sent.is_err() {
                        cancel_and_drain(&stream).await;
                        log.fail("client disconnected");
                        return;
                    }
                }

                let finished_count = reply.message.tool_calls().len();
                let candidates = reply.message.content.iter().filter_map(|block| match block {
                    ChatContentBlock::ToolCallCandidate {
                        value,
                        ..
                    } => Some(value),
                    _ => None,
                });
                for (offset, value) in candidates.enumerate() {
                    let index = finished_count + offset;
                    // Candidates carry partial markup as a JSON string document or a JSON object.
                    let raw = serde_json::from_str::<String>(&value.json).unwrap_or_else(|_| value.json.clone());
                    let deltas = tool_call_streamers.entry(index).or_insert_with(ToolCallStreamer::new).update(
                        index,
                        &raw,
                        &parameter_types,
                    );
                    let deltas = match deltas {
                        Ok(deltas) => deltas,
                        Err(error) => {
                            let message = error.to_string();
                            let _ = sender.send(Event::data(
                                serde_json::to_string(&oai_error_body(Status::BadRequest, "backend_error", &message))
                                    .unwrap_or_default(),
                            ));
                            cancel_and_drain(&stream).await;
                            log.fail(&message);
                            return;
                        },
                    };
                    for delta in deltas {
                        let sent = sender.send(Event::data(chunk_json(
                            &id,
                            &model,
                            created,
                            StreamDelta {
                                tool_calls: Some(vec![delta]),
                                ..StreamDelta::default()
                            },
                            None,
                            None,
                        )));
                        if sent.is_err() {
                            cancel_and_drain(&stream).await;
                            log.fail("client disconnected");
                            return;
                        }
                    }
                }

                let tool_calls = reply.message.tool_calls();
                while emitted_tool_calls < tool_calls.len() {
                    let index = emitted_tool_calls;
                    emitted_tool_calls += 1;
                    if tool_calls[index].arguments.json.contains(UNPARSED_ARGUMENTS_KEY) {
                        wrapped_arguments += 1;
                    }
                    let call = coerce_tool_call(&tool_calls[index], &parameter_types);
                    let delta = match tool_call_streamers.remove(&index) {
                        Some(mut streamer) => match streamer.finish(index, &call) {
                            Ok(delta) => delta,
                            Err(error) => {
                                let message = error.to_string();
                                let _ = sender.send(Event::data(
                                    serde_json::to_string(&oai_error_body(
                                        Status::BadRequest,
                                        "backend_error",
                                        &message,
                                    ))
                                    .unwrap_or_default(),
                                ));
                                cancel_and_drain(&stream).await;
                                log.fail(&message);
                                return;
                            },
                        },
                        None => oai_tool_call(Some(index), &call),
                    };
                    let sent = sender.send(Event::data(chunk_json(
                        &id,
                        &model,
                        created,
                        StreamDelta {
                            tool_calls: Some(vec![delta]),
                            ..StreamDelta::default()
                        },
                        None,
                        None,
                    )));
                    if sent.is_err() {
                        cancel_and_drain(&stream).await;
                        log.fail("client disconnected");
                        return;
                    }
                }

                if let Some(reason) = &reply.finish_reason {
                    finish_reason = map_finish_reason(reason);
                }
                final_stats = Some(reply.stats.clone());
                final_text = text;
                final_had_candidates = reply
                    .message
                    .content
                    .iter()
                    .any(|block| matches!(block, ChatContentBlock::ToolCallCandidate { .. }));
            },
            ChatSessionStreamChunk::ToolResults {
                ..
            } => {},
            ChatSessionStreamChunk::Error {
                error,
            } => {
                errored = true;
                log.fail(&error.to_string());
                // Committed 200 stream: report as an OpenAI-style error event.
                let body = stream_error_body(&error);
                let _ = sender.send(Event::data(serde_json::to_string(&body).unwrap_or_default()));
                break;
            },
        }
    }

    if !errored {
        // Flush withheld text that survived in the final message.
        // Text that was reclassified into tool calls is gone from it and stays suppressed.
        let start =
            (emitted..=final_text.len()).find(|&index| final_text.is_char_boundary(index)).unwrap_or(final_text.len());
        if final_text.len() > start {
            let sent = sender.send(Event::data(chunk_json(
                &id,
                &model,
                created,
                StreamDelta {
                    content: Some(final_text[start..].to_string()),
                    ..StreamDelta::default()
                },
                None,
                None,
            )));
            if sent.is_err() {
                cancel_and_drain(&stream).await;
                log.fail("client disconnected");
                return;
            }
        }
        // Same guard as the blocking path: calls the parser could not finalize must not
        // execute as a partial batch, so the turn reports a malformed tool call instead of
        // stalling on an absent or incomplete tool_calls array.
        if finish_reason == "tool_calls" && (emitted_tool_calls == 0 || final_had_candidates) {
            finish_reason = "malformed_tool_call".to_string();
        }
        let mut notes = Vec::new();
        if final_had_candidates {
            notes.push("model generated unfinished tool call(s)".to_string());
        }
        if wrapped_arguments > 0 {
            notes.push(format!("{wrapped_arguments} tool call(s) with unparseable arguments"));
        }
        log.finish(&finish_reason, final_stats.as_ref(), notes);
        let usage = final_stats
            .as_ref()
            .map_or_else(ChatCompletionUsage::default, |stats| usage_from_stats(stats, prefix_cache));
        let _ = sender.send(Event::data(chunk_json(
            &id,
            &model,
            created,
            StreamDelta::default(),
            Some(finish_reason),
            Some(usage),
        )));
    }
    let _ = sender.send(Event::data("[DONE]"));
}

#[allow(private_interfaces)]
#[post("/chat/completions", format = "json", data = "<body>")]
#[tracing::instrument(skip_all, parent = &request_info.span)]
pub async fn handle_chat_completions(
    _authorized: Authorized,
    body: Data<'_>,
    state: &State<ServerState>,
    chat: &State<ChatState>,
    request_info: &RequestInfo,
    content_type: &ContentType,
) -> ChatCompletionResult {
    let body = match body.open(ByteUnit::Mebibyte(64)).into_string().await {
        Ok(body) if body.is_complete() => body.into_inner(),
        Ok(_) => {
            return invalid_request_response("body", "request_too_large", "request body exceeds 64 MiB".to_string());
        },
        Err(error) => {
            return invalid_request_response("body", "invalid_body", format!("failed to read request body: {error}"));
        },
    };
    let log_body = if content_type.is_json() {
        serde_json::from_str::<serde_json::Value>(&body).map(|value| value.to_string()).unwrap_or_else(|_| body.clone())
    } else {
        body.clone()
    };
    tracing::debug!("--> {} {} body={}", request_info.method, request_info.uri, log_body);

    let mut request = match serde_json::from_str::<ChatCompletionRequest>(&body) {
        Ok(request) => request,
        Err(error) => {
            tracing::info!("rejected: {error}");
            return invalid_request_response(
                "body",
                "invalid_request",
                format!("failed to parse chat completion request: {error}"),
            );
        },
    };

    // Server-wide reasoning default, unless the request chose a thinking mode itself.
    if let Some(effort) = chat.defaults.reasoning_effort
        && request.reasoning_effort.is_none()
        && request.enable_thinking.is_none()
        && request.chat_template_kwargs.is_none()
    {
        request.reasoning_effort = Some(serde_json::Value::String(effort.to_string()));
    }

    let model = state.model_name.clone();
    let created = request_info.created_at;
    let is_stream = request.stream.unwrap_or(false);
    let log = RequestLog::start(
        is_stream,
        request.messages.len(),
        request.tools.as_ref().map_or(0, Vec::len),
        request.reasoning_effort.as_ref().and_then(serde_json::Value::as_str).or(Some("unspecified")),
    );

    if let Err((param, message)) = validate_sampling(&request) {
        log.fail(&message);
        return invalid_request_response(param, "out_of_range", message);
    }
    if chat.defaults.strict
        && let Err((param, message)) = validate_unsupported(&request)
    {
        log.fail(&message);
        return invalid_request_response(param, "unsupported_parameter", message);
    }
    let stops = match parse_stop(&request) {
        Ok(stops) => stops,
        Err(message) => {
            log.fail(&message);
            return invalid_request_response("stop", "invalid_stop", message);
        },
    };
    let config = match build_reply_config_with(&request, &chat.defaults) {
        Ok(config) => config,
        Err(error) => {
            log.fail(&error.message());
            return invalid_request_response("response_format", error.code(), error.message());
        },
    };
    let messages = match build_messages(&request, chat.thinking_support) {
        Ok(messages) => messages,
        Err(error) => {
            let param = error.param();
            let code = error.code();
            let detail = error.into_detail();
            log.fail(&detail);
            return invalid_request_response(param, code, detail);
        },
    };

    // The parser keeps every argument the text the model wrote; the declared
    // schemas restore the types when replies cross back into the OpenAI wire format.
    let parameter_types = tool_parameter_types(request.tools.as_deref());

    let id = request_info.id.as_str().to_owned();
    if is_stream {
        let session = Arc::clone(&chat.session);
        let (sender, receiver) = mpsc::unbounded_channel::<Event>();
        tokio::spawn(
            run_stream(session, messages, config, id, model, created, chat.prefix_cache, parameter_types, stops, sender, log)
                .in_current_span(),
        );
        let body: Pin<Box<dyn Stream<Item = Event> + Send>> = Box::pin(UnboundedReceiverStream::new(receiver));
        ChatCompletionResult::Stream(EventStream::from(body))
    } else {
        let session = Arc::clone(&chat.session);
        let (sender, receiver) = mpsc::unbounded_channel::<Vec<u8>>();
        tokio::spawn(
            run_blocking(
                session,
                messages,
                config,
                id,
                model,
                created,
                chat.prefix_cache,
                parameter_types,
                stops,
                sender,
                log,
            )
            .in_current_span(),
        );
        let body: Pin<Box<dyn Stream<Item = Vec<u8>> + Send>> = Box::pin(UnboundedReceiverStream::new(receiver));
        // Hand the body to Rocket immediately so it can write keepalives and
        // drop the receiver when the client disconnects. Any backend error
        // occurs after the 200 response is committed and is sent in the body.
        ChatCompletionResult::Json(Status::Ok, ByteStream::from(body))
    }
}

#[cfg(test)]
#[path = "../../unit/server/chat_completions_test.rs"]
mod tests;
