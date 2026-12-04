use serde::{Deserialize, Serialize};
use shoji::types::session::chat::ChatReplyFinishReason;

use crate::{
    cat::CatStateId,
    catalog::{CatalogModelEntry, CatalogSnapshotView},
    conversation_store::{ConversationRecord, ConversationSummary, MessageSender, MessageVersionRecord, StoredMessage},
    events::RuntimeSessionSnapshot,
    family_view::{ModelFamilyGroup, format_model_size},
    markdown::{MarkdownDocument, parse_markdown},
    sampling::{SamplingDefaultsView, SamplingPolicyPayload},
    settings::AppSettings,
    theme::{ThemeMode, ThemePalette},
    transcript::{SessionOutputStats, TranscriptItem},
};

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(tag = "route", rename_all = "camelCase", rename_all_fields = "camelCase")]
pub enum AppRoute {
    #[default]
    Welcome,
    NewChat,
    Chat {
        chat_id: String,
    },
    ChatsList,
    Models,
    Settings,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WelcomeViewModel {
    pub title: String,
    pub subtitle: String,
    pub cta_label: String,
    pub telemetry_label: String,
    pub analytics_enabled: bool,
    pub visible: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FooterViewModel {
    pub visible: bool,
    pub status: String,
    pub label: String,
    pub short_label: String,
    pub can_eject: bool,
    pub app_version: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SidebarViewModel {
    pub recent_chats: Vec<ConversationSummary>,
    pub selected_chat_id: Option<String>,
    pub footer: FooterViewModel,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MessageRowViewModel {
    pub id: String,
    pub sender: MessageSender,
    pub model_name: Option<String>,
    pub timestamp_ms: i64,
    pub text: String,
    pub document: MarkdownDocument,
    pub reasoning_text: Option<String>,
    pub transcript: Vec<TranscriptItem>,
    pub stats: Option<SessionOutputStats>,
    pub version_index: usize,
    pub version_count: usize,
    pub attachment_hashes: Vec<String>,
    pub error: Option<String>,
}

impl From<&StoredMessage> for MessageRowViewModel {
    fn from(msg: &StoredMessage) -> Self {
        let text = msg.active_text().to_string();
        let reasoning_text = msg.active_reasoning().map(str::to_string);
        let active_v: Option<&MessageVersionRecord> = msg.versions.get(msg.current_version_index);
        let stats = active_v.and_then(|v| v.stats.clone()).or_else(|| msg.stats.clone());
        let transcript =
            active_v.and_then(|v| v.transcript.clone()).or_else(|| msg.transcript.clone()).unwrap_or_default();
        let error = active_v.and_then(|v| v.error.clone()).or_else(|| msg.error.clone());
        Self {
            id: msg.id.clone(),
            sender: msg.sender,
            model_name: active_v
                .and_then(|v| (!v.model_name.is_empty()).then(|| v.model_name.clone()))
                .or_else(|| msg.model_name.clone()),
            timestamp_ms: active_v.map(|v| v.timestamp_ms).unwrap_or(msg.timestamp_ms),
            document: parse_markdown(&text),
            text,
            reasoning_text,
            transcript,
            stats,
            version_index: msg.current_version_index,
            version_count: msg.versions.len().max(1),
            attachment_hashes: active_v
                .map(|v| v.attachment_hashes.clone())
                .unwrap_or_else(|| msg.attachment_hashes.clone()),
            error,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ChatThreadViewModel {
    pub id: String,
    pub title: String,
    pub model_repo_id: Option<String>,
    pub model_name: Option<String>,
    pub is_generating: bool,
    pub cat_state: CatStateId,
    pub messages: Vec<MessageRowViewModel>,
    pub finish_reason: Option<ChatReplyFinishReason>,
}

impl ChatThreadViewModel {
    pub fn from_record(
        record: &ConversationRecord,
        is_generating: bool,
        cat_state: CatStateId,
    ) -> Self {
        Self {
            id: record.id.clone(),
            title: record.title.clone(),
            model_repo_id: record.model_repo_id.clone(),
            model_name: record.model_name.clone(),
            is_generating,
            cat_state,
            messages: record.messages.iter().map(MessageRowViewModel::from).collect(),
            finish_reason: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ComposerViewModel {
    pub selected_model_repo_id: Option<String>,
    pub selected_model_name: String,
    pub reasoning_support: uzu::engine::ReasoningSupport,
    pub supports_tools: bool,
    pub supports_vision: bool,
    pub sampling_policy: SamplingPolicyPayload,
    pub sampling_defaults: Option<SamplingDefaultsView>,
    pub can_send: bool,
    pub is_generating: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CatalogModelRowViewModel {
    pub model: CatalogModelEntry,
    pub size_label: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CatalogViewModel {
    pub seq: u64,
    pub storage_seq: u64,
    pub complete: bool,
    pub families: Vec<ModelFamilyGroup>,
    pub rows: Vec<CatalogModelRowViewModel>,
}

impl From<CatalogSnapshotView> for CatalogViewModel {
    fn from(snapshot: CatalogSnapshotView) -> Self {
        let rows = snapshot
            .models
            .into_iter()
            .map(|model| CatalogModelRowViewModel {
                size_label: format_model_size(model.size_bytes),
                model,
            })
            .collect();
        Self {
            seq: snapshot.seq,
            storage_seq: snapshot.storage_seq,
            complete: snapshot.complete,
            families: snapshot.families,
            rows,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SettingsViewModel {
    pub theme: ThemeMode,
    pub palette: ThemePalette,
    pub chat_width: u32,
    pub zoom: f64,
    pub analytics_enabled: bool,
    pub model_chat_naming_enabled: Option<bool>,
    pub auto_eject_enabled: bool,
    pub auto_eject_minutes: f64,
    pub global_instructions: String,
}

impl SettingsViewModel {
    pub fn from_settings(
        settings: &AppSettings,
        system_dark: bool,
    ) -> Self {
        Self {
            theme: settings.theme,
            palette: ThemePalette::resolve(settings.theme, system_dark),
            chat_width: settings.chat_width,
            zoom: settings.snapped_zoom(),
            analytics_enabled: settings.analytics_enabled,
            model_chat_naming_enabled: settings.model_chat_naming_enabled,
            auto_eject_enabled: settings.auto_eject_enabled,
            auto_eject_minutes: settings.auto_eject_minutes,
            global_instructions: settings.global_instructions.clone(),
        }
    }
}

pub fn build_footer_view_model(
    runtime: Option<&RuntimeSessionSnapshot>,
    models: &[CatalogModelEntry],
    runtime_busy: bool,
    is_apple_host: bool,
) -> FooterViewModel {
    let _ = is_apple_host;
    match runtime {
        None => FooterViewModel {
            visible: false,
            status: "hidden".to_string(),
            label: String::new(),
            short_label: String::new(),
            can_eject: false,
            app_version: env!("CARGO_PKG_VERSION").to_string(),
        },
        Some(rt) => {
            let full_name = models
                .iter()
                .find(|m| m.repo_id == rt.repo_id)
                .map(|m| m.name.clone())
                .unwrap_or_else(|| rt.repo_id.clone());
            let split = crate::family_view::split_model_name(&full_name);
            let short_label = match split.variant {
                Some(v) => format!("{} {v}", split.base),
                None => split.base,
            };
            let status = if rt.ejecting {
                "ejecting"
            } else if rt.loading {
                "loading"
            } else if rt.active {
                "ready"
            } else {
                "hidden"
            };
            FooterViewModel {
                visible: status != "hidden",
                status: status.to_string(),
                label: full_name,
                short_label,
                can_eject: rt.active && !rt.loading && !rt.ejecting && !runtime_busy,
                app_version: env!("CARGO_PKG_VERSION").to_string(),
            }
        },
    }
}
