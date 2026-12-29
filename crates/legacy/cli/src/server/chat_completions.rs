use std::{any::Any, collections::HashMap, path::PathBuf, pin::Pin, str::FromStr, sync::Arc};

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
    session::chat::{
        ChatSession, ChatSessionError, ChatSessionStream, ChatSessionStreamChunk, MongrelKVValidator,
        UNPARSED_ARGUMENTS_KEY,
    },
    types::{
        basic::{BackendError, Grammar, ReasoningEffort, SamplingMethod, SamplingSeed},
        session::chat::{
            ChatContentBlock, ChatMessage, ChatReplyConfig, ChatReplyFinishReason, ChatReplyStats, ChatRole,
        },
    },
};
use uzu_engine::mongrelkv::{
    MongrelKVConfig, MongrelKVError, MongrelKVRequest, VerifiedMongrelKVPage, load_and_verify_page, parse_rope_style,
    standard_prefix_cache_salt, verify_page_bytes,
};

use crate::{
    common::thinking::ThinkingSupport,
    server::{
        MongrelKVPageStore, ServerState,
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
    pub mongrel_kv_config: Arc<MongrelKVConfig>,
    pub mongrel_kv_validator: Option<MongrelKVValidator>,
    pub mongrel_kv_page_store: Arc<MongrelKVPageStore>,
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
    #[serde(default)]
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
    // Additional thinking/reasoning/extra_body fields inspected fail-closed on MongrelKV turns.
    #[serde(default)]
    pub thinking: Option<serde_json::Value>,
    #[serde(default)]
    pub reasoning: Option<serde_json::Value>,
    #[serde(default)]
    pub extra_body: Option<serde_json::Value>,
    // Raw value so invalid MongrelKV specs return HTTP 400 invalid_request_error (not Rocket's 422).
    #[serde(default)]
    pub mongrel_kv: Option<serde_json::Value>,
    // Optional caller prefix-cache partition salt; standard requests are escaped via
    // `standard_prefix_cache_salt` so they can never forge `mongrelkv:`.
    #[serde(default)]
    pub cache_salt: Option<String>,
    #[serde(default)]
    #[allow(dead_code)]
    pub model: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct OaiMongrelKVRequest {
    #[serde(default)]
    pub page_path: Option<String>,
    #[serde(default)]
    pub page_handle: Option<String>,
    #[serde(default)]
    pub pos_offset: u32,
    #[serde(default)]
    pub tenant_id: Option<String>,
    #[serde(default)]
    pub system_prompt_sha256: Option<String>,
    #[serde(default)]
    pub base_fingerprint: Option<String>,
    #[serde(default)]
    pub captured_token_origin: Option<u32>,
    #[serde(default)]
    pub expected_crc32: Option<u32>,
    #[serde(default)]
    pub expected_sha256: Option<String>,
    #[serde(default)]
    pub rope_base: Option<f64>,
    #[serde(default)]
    pub rope_dim: Option<usize>,
    #[serde(default)]
    pub rope_style: Option<String>,
}

#[derive(Debug)]
pub(crate) struct MongrelKVRequestError {
    pub code: &'static str,
    pub message: String,
}

/// Extract the canonical effective system prompt from leading `system` /
/// `developer` messages (matching `merge_adjacent_system_messages`). Fails
/// closed on non-text content parts, tool/reasoning metadata, or non-leading
/// `system`/`developer` messages.
pub(crate) fn extract_effective_system_prompt(messages: &[OaiMessage]) -> Result<String, MongrelKVRequestError> {
    let mut effective = String::new();
    let mut saw_non_system = false;
    let mut has_system_text = false;

    for message in messages {
        let is_system = matches!(to_chat_role(&message.role), ChatRole::System {});
        if !is_system {
            saw_non_system = true;
            continue;
        }
        if saw_non_system {
            return Err(MongrelKVRequestError {
                code: "invalid_system_prompt",
                message: "non-leading system/developer messages are forbidden with mongrel_kv".to_string(),
            });
        }
        if message.has_image() {
            return Err(MongrelKVRequestError {
                code: "invalid_system_prompt",
                message: "system/developer messages must contain only text when using mongrel_kv".to_string(),
            });
        }
        if message.tool_call_id.is_some()
            || message.tool_calls.as_ref().is_some_and(|calls| !calls.is_empty())
            || message.reasoning_content.as_ref().is_some_and(|reasoning| !reasoning.is_empty())
        {
            return Err(MongrelKVRequestError {
                code: "invalid_system_prompt",
                message: "system/developer messages cannot carry tool calls or reasoning with mongrel_kv".to_string(),
            });
        }
        let mut msg_text = String::new();
        for part in &message.content {
            match part {
                OaiContentPart::Text(text) => msg_text.push_str(text),
                OaiContentPart::Image(_) => {
                    return Err(MongrelKVRequestError {
                        code: "invalid_system_prompt",
                        message: "system/developer messages must contain only text when using mongrel_kv".to_string(),
                    });
                },
            }
        }
        if !msg_text.is_empty() {
            if has_system_text {
                effective.push_str("\n\n");
            }
            effective.push_str(&msg_text);
            has_system_text = true;
        }
    }

    Ok(effective)
}

fn is_disabled_effort_str(raw: &str) -> bool {
    matches!(raw.trim().to_ascii_lowercase().as_str(), "" | "none" | "off" | "disabled")
}

fn is_zero_or_null_budget(val: &serde_json::Value) -> bool {
    match val {
        serde_json::Value::Null => true,
        serde_json::Value::Number(n) => n.as_u64() == Some(0) || n.as_i64() == Some(0) || n.as_f64() == Some(0.0),
        _ => false,
    }
}

fn validate_disabled_thinking_value(
    val: &serde_json::Value,
    field: &str,
) -> Result<(), MongrelKVRequestError> {
    match val {
        serde_json::Value::Null | serde_json::Value::Bool(false) => Ok(()),
        serde_json::Value::Object(map) => {
            if let Some(ty) = map.get("type").filter(|v| !v.is_null()) {
                let ok = ty.as_str().is_some_and(is_disabled_effort_str);
                if !ok {
                    return Err(MongrelKVRequestError {
                        code: "invalid_mongrel_kv_request",
                        message: format!("{field}.type cannot enable thinking on MongrelKV turns"),
                    });
                }
            }
            if let Some(enabled) = map.get("enabled").filter(|v| !v.is_null())
                && enabled.as_bool() != Some(false)
            {
                return Err(MongrelKVRequestError {
                    code: "invalid_mongrel_kv_request",
                    message: format!("{field}.enabled cannot enable thinking on MongrelKV turns"),
                });
            }
            for effort_key in ["effort", "effort_name", "reasoning_effort"] {
                if let Some(ev) = map.get(effort_key).filter(|v| !v.is_null()) {
                    let ok = ev.as_str().is_some_and(is_disabled_effort_str);
                    if !ok {
                        return Err(MongrelKVRequestError {
                            code: "invalid_mongrel_kv_request",
                            message: format!("{field}.{effort_key} cannot enable reasoning on MongrelKV turns"),
                        });
                    }
                }
            }
            for budget_key in
                ["budget_tokens", "max_tokens", "thinking_budget", "max_thinking_tokens", "reasoning_budget"]
            {
                if let Some(bv) = map.get(budget_key)
                    && !is_zero_or_null_budget(bv)
                {
                    return Err(MongrelKVRequestError {
                        code: "invalid_mongrel_kv_request",
                        message: format!(
                            "{field}.{budget_key} cannot set a thinking/reasoning budget on MongrelKV turns"
                        ),
                    });
                }
            }
            Ok(())
        },
        _ => Err(MongrelKVRequestError {
            code: "invalid_mongrel_kv_request",
            message: format!("{field} cannot enable thinking/reasoning on MongrelKV turns"),
        }),
    }
}

fn validate_thinking_container(
    val: &serde_json::Value,
    prefix: &str,
    depth: u8,
) -> Result<(), MongrelKVRequestError> {
    if val.is_null() {
        return Ok(());
    }
    if depth > 4 {
        return Err(MongrelKVRequestError {
            code: "invalid_mongrel_kv_request",
            message: format!("{prefix} nesting exceeds maximum allowed depth on MongrelKV turns"),
        });
    }
    let Some(map) = val.as_object() else {
        return Err(MongrelKVRequestError {
            code: "invalid_mongrel_kv_request",
            message: format!("{prefix} must be a JSON object on MongrelKV turns"),
        });
    };
    if let Some(v) = map.get("enable_thinking")
        && !matches!(v, serde_json::Value::Null | serde_json::Value::Bool(false))
    {
        return Err(MongrelKVRequestError {
            code: "invalid_mongrel_kv_request",
            message: format!("{prefix}.enable_thinking cannot be enabled on MongrelKV turns"),
        });
    }
    if let Some(v) = map.get("preserve_thinking")
        && !matches!(v, serde_json::Value::Null | serde_json::Value::Bool(false))
    {
        return Err(MongrelKVRequestError {
            code: "invalid_mongrel_kv_request",
            message: format!("{prefix}.preserve_thinking cannot be enabled on MongrelKV turns"),
        });
    }
    for effort_key in ["reasoning_effort", "effort", "effort_name"] {
        if let Some(v) = map.get(effort_key).filter(|v| !v.is_null()) {
            let ok = v.as_str().is_some_and(is_disabled_effort_str);
            if !ok {
                return Err(MongrelKVRequestError {
                    code: "invalid_mongrel_kv_request",
                    message: format!("{prefix}.{effort_key} cannot enable thinking/reasoning on MongrelKV turns"),
                });
            }
        }
    }
    if let Some(v) = map.get("thinking") {
        validate_disabled_thinking_value(v, &format!("{prefix}.thinking"))?;
    }
    if let Some(v) = map.get("reasoning") {
        validate_disabled_thinking_value(v, &format!("{prefix}.reasoning"))?;
    }
    for budget_key in ["thinking_budget", "max_thinking_tokens", "reasoning_budget", "budget_tokens"] {
        if let Some(v) = map.get(budget_key)
            && !is_zero_or_null_budget(v)
        {
            return Err(MongrelKVRequestError {
                code: "invalid_mongrel_kv_request",
                message: format!("{prefix}.{budget_key} cannot set a thinking/reasoning budget on MongrelKV turns"),
            });
        }
    }
    if let Some(nested) = map.get("chat_template_kwargs") {
        validate_thinking_container(nested, &format!("{prefix}.chat_template_kwargs"), depth + 1)?;
    }
    if let Some(nested) = map.get("extra_body") {
        validate_thinking_container(nested, &format!("{prefix}.extra_body"), depth + 1)?;
    }
    Ok(())
}

pub(crate) fn reject_thinking_for_mongrel_kv(request: &ChatCompletionRequest) -> Result<(), MongrelKVRequestError> {
    if let Some(val) = &request.enable_thinking
        && !matches!(val, serde_json::Value::Null | serde_json::Value::Bool(false))
    {
        return Err(MongrelKVRequestError {
            code: "invalid_mongrel_kv_request",
            message: "enable_thinking cannot be enabled on MongrelKV turns".to_string(),
        });
    }
    if let Some(val) = &request.reasoning_effort
        && !val.is_null()
        && !val.as_str().is_some_and(is_disabled_effort_str)
    {
        return Err(MongrelKVRequestError {
            code: "invalid_mongrel_kv_request",
            message: "reasoning_effort cannot enable thinking on MongrelKV turns".to_string(),
        });
    }
    if let Some(val) = &request.thinking {
        validate_disabled_thinking_value(val, "thinking")?;
    }
    if let Some(val) = &request.reasoning {
        validate_disabled_thinking_value(val, "reasoning")?;
    }
    if let Some(val) = &request.chat_template_kwargs {
        validate_thinking_container(val, "chat_template_kwargs", 0)?;
    }
    if let Some(val) = &request.extra_body {
        validate_thinking_container(val, "extra_body", 0)?;
    }
    Ok(())
}

#[cfg(test)]
pub(crate) fn parse_and_verify_mongrel_kv(
    raw: &serde_json::Value,
    messages: &[OaiMessage],
    config: &MongrelKVConfig,
) -> Result<Arc<VerifiedMongrelKVPage>, MongrelKVRequestError> {
    parse_and_verify_mongrel_kv_with_store(raw, messages, config, None)
}

pub(crate) fn parse_and_verify_mongrel_kv_with_store(
    raw: &serde_json::Value,
    messages: &[OaiMessage],
    config: &MongrelKVConfig,
    page_store: Option<&MongrelKVPageStore>,
) -> Result<Arc<VerifiedMongrelKVPage>, MongrelKVRequestError> {
    if !config.is_enabled() {
        return Err(MongrelKVRequestError {
            code: "mongrel_kv_disabled",
            message: MongrelKVError::Disabled.to_string(),
        });
    }
    let parsed: OaiMongrelKVRequest = serde_json::from_value(raw.clone()).map_err(|error| MongrelKVRequestError {
        code: "invalid_mongrel_kv_request",
        message: format!("invalid mongrel_kv request object: {error}"),
    })?;
    let has_path = parsed.page_path.as_deref().is_some_and(|p| !p.trim().is_empty());
    let has_handle = parsed.page_handle.as_deref().is_some_and(|h| !h.trim().is_empty());
    if has_path == has_handle {
        return Err(MongrelKVRequestError {
            code: "invalid_mongrel_kv_request",
            message: "mongrel_kv must specify exactly one non-empty `page_path` or `page_handle`".to_string(),
        });
    }
    if parsed.pos_offset != 0 {
        return Err(MongrelKVRequestError {
            code: "unsupported_mongrel_kv_pos_offset",
            message: format!(
                "HTTP /v1/chat/completions resets session state before hydration and requires pos_offset == 0 (got {})",
                parsed.pos_offset
            ),
        });
    }
    let effective_system_prompt = extract_effective_system_prompt(messages)?;
    let actual_sys_sha = mongrelkv::sha256_hex(effective_system_prompt.as_bytes());
    if let Some(ref client_sys_sha) = parsed.system_prompt_sha256 {
        let parsed_client = mongrelkv::security::parse_hex_32(client_sys_sha, "mongrel_kv.system_prompt_sha256")
            .map_err(|error| MongrelKVRequestError {
                code: "mongrel_kv_security_error",
                message: error.to_string(),
            })?;
        let actual_bytes = mongrelkv::security::parse_hex_32(&actual_sys_sha, "effective system_prompt_sha256")
            .expect("sha256_hex is 64 hex chars");
        if !mongrelkv::constant_time_eq(&parsed_client, &actual_bytes) {
            return Err(MongrelKVRequestError {
                code: "mongrel_kv_security_error",
                message: "mongrel_kv.system_prompt_sha256 does not match the request's effective system prompt"
                    .to_string(),
            });
        }
    }
    let rope_style =
        parsed.rope_style.as_deref().map(parse_rope_style).transpose().map_err(|error| MongrelKVRequestError {
            code: "invalid_mongrel_kv_request",
            message: error.to_string(),
        })?;
    let map_mk_error = |error: MongrelKVError| {
        let code = match &error {
            MongrelKVError::Disabled => "mongrel_kv_disabled",
            MongrelKVError::Security(_) => "mongrel_kv_security_error",
            MongrelKVError::UnsupportedArchitecture(_) => "unsupported_mongrel_kv_architecture",
            MongrelKVError::Validation(_)
            | MongrelKVError::GeometryMismatch(_)
            | MongrelKVError::PositionOffsetMismatch {
                ..
            }
            | MongrelKVError::ContextLengthExceeded {
                ..
            }
            | MongrelKVError::Backend(_) => "invalid_mongrel_kv_page",
        };
        MongrelKVRequestError {
            code,
            message: error.to_string(),
        }
    };
    if let Some(handle) = parsed.page_handle.as_deref().filter(|h| !h.trim().is_empty()) {
        let Some(store) = page_store else {
            return Err(MongrelKVRequestError {
                code: "mongrel_kv_disabled",
                message: "MongrelKV page cache is unavailable".to_string(),
            });
        };
        let tenant = parsed.tenant_id.as_deref().unwrap_or("default");
        let cached = store.get(tenant, handle).map_err(|(code, message)| MongrelKVRequestError {
            code,
            message,
        })?;
        let request = MongrelKVRequest {
            page_path: PathBuf::new(),
            pos_offset: parsed.pos_offset,
            tenant_id: Some(tenant.to_string()),
            system_prompt_sha256: Some(actual_sys_sha),
            base_fingerprint: parsed.base_fingerprint,
            captured_token_origin: parsed.captured_token_origin,
            expected_crc32: parsed.expected_crc32,
            expected_sha256: parsed.expected_sha256.or(Some(cached.sha256)),
            rope_base: parsed.rope_base,
            rope_dim: parsed.rope_dim,
            rope_style,
        };
        return verify_page_bytes(&cached.blob, None, None, &request, config).map(Arc::new).map_err(map_mk_error);
    }
    let request = MongrelKVRequest {
        page_path: PathBuf::from(parsed.page_path.unwrap_or_default()),
        pos_offset: parsed.pos_offset,
        tenant_id: parsed.tenant_id,
        system_prompt_sha256: Some(actual_sys_sha),
        base_fingerprint: parsed.base_fingerprint,
        captured_token_origin: parsed.captured_token_origin,
        expected_crc32: parsed.expected_crc32,
        expected_sha256: parsed.expected_sha256,
        rope_base: parsed.rope_base,
        rope_dim: parsed.rope_dim,
        rope_style,
    };
    load_and_verify_page(&request, config).map(Arc::new).map_err(map_mk_error)
}

pub(crate) fn request_isolation_salt(
    verified_page: Option<&VerifiedMongrelKVPage>,
    user_cache_salt: Option<&str>,
) -> String {
    match verified_page {
        Some(page) => page.isolation_salt.clone(),
        None => standard_prefix_cache_salt(user_cache_salt),
    }
}

pub(crate) fn prefix_cache_salt_matches(
    active_salt: Option<&str>,
    desired_salt: &str,
) -> bool {
    active_salt.is_some_and(|active| active == desired_salt)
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
    build_messages_with_mongrel_kv(request, thinking_support, request.mongrel_kv.is_some())
}

pub(crate) fn build_messages_with_mongrel_kv(
    request: &ChatCompletionRequest,
    thinking_support: ThinkingSupport,
    mongrel_kv_active: bool,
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
    let requested = requested_reasoning_effort(request)?;
    let effective_effort = if mongrel_kv_active {
        if let Some((effort, source)) = requested
            && effort != ReasoningEffort::Disabled
        {
            return Err(source.error("mongrel_kv requires thinking/reasoning to be disabled".to_string()));
        }
        if let Some(kwargs) = request.chat_template_kwargs.as_ref().and_then(serde_json::Value::as_object) {
            if let Some(val) = kwargs.get("thinking").filter(|v| !v.is_null())
                && validate_disabled_thinking_value(val, "chat_template_kwargs.thinking").is_err()
            {
                return Err(MessageBuildError::EnableThinking(
                    "mongrel_kv requires chat_template_kwargs.thinking to be disabled".to_string(),
                ));
            }
            if let Some(val) = kwargs.get("reasoning_effort").filter(|v| !v.is_null()) {
                let raw = val.as_str().ok_or_else(|| {
                    MessageBuildError::ReasoningEffort(
                        "chat_template_kwargs.reasoning_effort must be a string".to_string(),
                    )
                })?;
                let parsed = ReasoningEffort::from_str(raw).map_err(MessageBuildError::ReasoningEffort)?;
                if parsed != ReasoningEffort::Disabled {
                    return Err(MessageBuildError::ReasoningEffort(
                        "mongrel_kv requires thinking/reasoning to be disabled".to_string(),
                    ));
                }
            }
        }
        if let Err(err) = reject_thinking_for_mongrel_kv(request) {
            return Err(MessageBuildError::EnableThinking(err.message));
        }
        thinking_support.fulfill_requested_effort(ReasoningEffort::Disabled).map_err(|detail| {
            MessageBuildError::EnableThinking(format!("mongrel_kv requires disabling thinking: {detail}"))
        })?
    } else if let Some((effort, source)) = requested {
        thinking_support.fulfill_requested_effort(effort).map_err(|detail| source.error(detail))?
    } else {
        None
    };

    if let Some(effort) = effective_effort {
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
    Ok(())
}

fn build_reply_config(request: &ChatCompletionRequest) -> Result<ChatReplyConfig, ResponseFormatError> {
    let token_limit = request.max_completion_tokens.or(request.max_tokens);
    let mut config = ChatReplyConfig::default().with_token_limit(token_limit);

    if request.temperature.is_some_and(|temperature| temperature <= 0.0) {
        config = config.with_sampling_method(SamplingMethod::Greedy {});
    } else if request.temperature.is_some() || request.top_p.is_some() || request.top_k.is_some() {
        config = config.with_sampling_method(SamplingMethod::Stochastic {
            temperature: request.temperature,
            top_k: request.top_k,
            top_p: request.top_p,
            min_p: None,
            repetition_penalty: None,
            suffix_repetition_length: None,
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
        Some(ResponseFormat::Text) | None => config,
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
    verified_page: Option<Arc<VerifiedMongrelKVPage>>,
    user_cache_salt: Option<&str>,
) -> Result<Vec<ChatMessage>, uzu::session::chat::ChatSessionError> {
    let desired_salt = request_isolation_salt(verified_page.as_deref(), user_cache_salt);
    let active_salt = session.active_isolation_salt().await;
    let salt_matches = prefix_cache_salt_matches(active_salt.as_deref(), &desired_salt);

    if prefix_cache && salt_matches {
        let current = session.messages().await;
        if !current.is_empty() && messages.len() > current.len() && messages_have_prefix(&messages, &current) {
            return Ok(messages.split_off(current.len()));
        }
    }

    session.reset().await?;
    if let Some(page) = verified_page {
        let isolation_salt = page.isolation_salt.clone();
        let payload: Arc<dyn Any + Send + Sync> = page;
        session.hydrate_mongrelkv(payload, isolation_salt).await?;
    } else {
        session.set_standard_isolation_salt(desired_salt).await;
    }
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

#[allow(clippy::too_many_arguments)]
async fn run_blocking(
    session: Arc<Mutex<ChatSession>>,
    messages: Vec<ChatMessage>,
    config: ChatReplyConfig,
    id: String,
    model: String,
    created: i64,
    prefix_cache: bool,
    verified_page: Option<Arc<VerifiedMongrelKVPage>>,
    user_cache_salt: Option<String>,
    parameter_types: ToolParameterTypes,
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
    let input = match prepare_input(&session, messages, prefix_cache, verified_page, user_cache_salt.as_deref()).await {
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

#[allow(clippy::too_many_arguments)]
async fn run_stream(
    session: Arc<Mutex<ChatSession>>,
    messages: Vec<ChatMessage>,
    config: ChatReplyConfig,
    id: String,
    model: String,
    created: i64,
    prefix_cache: bool,
    verified_page: Option<Arc<VerifiedMongrelKVPage>>,
    user_cache_salt: Option<String>,
    parameter_types: ToolParameterTypes,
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
    let input = match prepare_input(&session, messages, prefix_cache, verified_page, user_cache_salt.as_deref()).await {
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
                let text = reply.message.text().unwrap_or_default();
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

    let request = match serde_json::from_str::<ChatCompletionRequest>(&body) {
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
    let config = match build_reply_config(&request) {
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

    let verified_page = match &request.mongrel_kv {
        Some(raw) => {
            if let Err(error) = reject_thinking_for_mongrel_kv(&request) {
                log.fail(&error.message);
                return invalid_request_response("mongrel_kv", error.code, error.message);
            }
            if request.messages.iter().any(OaiMessage::has_image) {
                let detail = "mongrel_kv cannot be combined with image content parts".to_string();
                log.fail(&detail);
                return invalid_request_response("mongrel_kv", "unsupported_mongrel_kv_multimodal", detail);
            }
            match parse_and_verify_mongrel_kv_with_store(
                raw,
                &request.messages,
                &chat.mongrel_kv_config,
                Some(&chat.mongrel_kv_page_store),
            ) {
                Ok(page) => {
                    let Some(validator) = chat.mongrel_kv_validator.as_ref() else {
                        let detail = "MongrelKV hydration is only supported on local token backends".to_string();
                        log.fail(&detail);
                        return invalid_request_response("mongrel_kv", "unsupported_mongrel_kv_architecture", detail);
                    };
                    if let Err(detail) = validator(Arc::clone(&page) as Arc<dyn Any + Send + Sync>) {
                        log.fail(&detail);
                        return invalid_request_response("mongrel_kv", "invalid_mongrel_kv_page", detail);
                    }
                    Some(page)
                },
                Err(error) => {
                    log.fail(&error.message);
                    return invalid_request_response("mongrel_kv", error.code, error.message);
                },
            }
        },
        None => None,
    };
    let user_cache_salt = request.cache_salt.clone();

    // The parser keeps every argument the text the model wrote; the declared
    // schemas restore the types when replies cross back into the OpenAI wire format.
    let parameter_types = tool_parameter_types(request.tools.as_deref());

    let id = request_info.id.as_str().to_owned();
    if is_stream {
        let session = Arc::clone(&chat.session);
        let (sender, receiver) = mpsc::unbounded_channel::<Event>();
        tokio::spawn(
            run_stream(
                session,
                messages,
                config,
                id,
                model,
                created,
                chat.prefix_cache,
                verified_page,
                user_cache_salt,
                parameter_types,
                sender,
                log,
            )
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
                verified_page,
                user_cache_salt,
                parameter_types,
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
