use serde::{Deserialize, Serialize};

/// The engine a catalog is requested for. The registry answers with the checkpoints built for it.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct Backend {
    pub identifier: String,
    pub version: String,
}
