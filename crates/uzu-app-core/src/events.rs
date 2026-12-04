use std::sync::atomic::{AtomicU64, Ordering};

use serde::{Deserialize, Serialize};
use shoji::types::session::chat::ChatReplyFinishReason;
use tokio::sync::broadcast;

use crate::transcript::{SessionOutputStats, TranscriptItem};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AppEventEnvelope {
    pub seq: u64,
    pub event: AppEvent,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DownloadEventSnapshot {
    pub seq: u64,
    pub repo_id: String,
    pub identifier: String,
    pub phase: DownloadPhaseKind,
    pub downloaded_bytes: u64,
    pub total_bytes: u64,
    pub error_message: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum DownloadPhaseKind {
    NotDownloaded,
    Initializing,
    Downloading,
    Paused,
    Downloaded,
    Locked,
    Error,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RuntimeSessionSnapshot {
    pub repo_id: String,
    pub identifier: String,
    pub loading: bool,
    pub ejecting: bool,
    pub active: bool,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ParsedTextSnapshot {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub chain_of_thought: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub response: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "camelCase", rename_all_fields = "camelCase")]
pub enum AppEvent {
    CatalogUpdated,
    DownloadUpdated(DownloadEventSnapshot),
    RuntimeSessionUpdated(RuntimeSessionSnapshot),
    StreamDelta {
        chat_id: String,
        run_id: String,
        item_index: usize,
        delta: String,
    },
    StreamTranscript {
        chat_id: String,
        run_id: String,
        items: Vec<TranscriptItem>,
    },
    StreamChatName {
        chat_id: String,
        run_id: String,
        title: String,
    },
    StreamFinished {
        chat_id: String,
        run_id: String,
        text: String,
        stats: SessionOutputStats,
        finish_reason: Option<ChatReplyFinishReason>,
        parsed: Option<ParsedTextSnapshot>,
        chat_name: Option<String>,
        transcript: Vec<TranscriptItem>,
    },
    StreamFailed {
        chat_id: String,
        run_id: String,
        error: String,
    },
    ConversationsUpdated,
    ConversationUpdated {
        chat_id: String,
    },
    SettingsUpdated,
    ZoomUpdated {
        level: f64,
    },
    StorageChanged,
}

#[derive(Debug)]
pub struct EventBus {
    seq: AtomicU64,
    sender: broadcast::Sender<AppEventEnvelope>,
}

impl Default for EventBus {
    fn default() -> Self {
        Self::new()
    }
}

impl EventBus {
    pub fn new() -> Self {
        let (sender, _) = broadcast::channel(512);
        Self {
            seq: AtomicU64::new(0),
            sender,
        }
    }

    pub fn current_seq(&self) -> u64 {
        self.seq.load(Ordering::SeqCst)
    }

    pub fn emit(
        &self,
        event: AppEvent,
    ) -> u64 {
        let seq = self.seq.fetch_add(1, Ordering::SeqCst) + 1;
        let _ = self.sender.send(AppEventEnvelope {
            seq,
            event,
        });
        seq
    }

    pub fn subscribe(&self) -> broadcast::Receiver<AppEventEnvelope> {
        self.sender.subscribe()
    }
}
