use serde::{Deserialize, Serialize};
use shoji::types::basic::TokenId;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TokensConfig {
    pub bos_token_id: Option<TokenId>,
    pub eos_token_id: Option<TokenId>,
    pub stop_token_ids: Vec<TokenId>,
    pub banned_token_ids: Vec<TokenId>,
    #[serde(default)]
    pub image_pad_token: Option<String>,
    /// Optional sampled role marker outside the reply parser's content groups.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub assistant_message_token: Option<String>,
}
