mod config;
mod finish_reason;
mod stats;

pub use config::ChatReplyConfig;
pub use finish_reason::ChatReplyFinishReason;
use serde::{Deserialize, Serialize};
pub use stats::{ChatReplyJoulesPerToken, ChatReplySpeculatorStats, ChatReplyStats, ReplyEnergy};

use crate::types::session::chat::ChatMessage;

#[mirai_bindings::export(Structure(Class))]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChatReply {
    pub message: ChatMessage,
    pub stats: ChatReplyStats,
    pub finish_reason: Option<ChatReplyFinishReason>,
}
