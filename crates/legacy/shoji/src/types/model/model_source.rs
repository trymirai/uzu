use serde::{Deserialize, Serialize};

#[mirai_bindings::export(Enumeration)]
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ModelSource {
    /// The Hugging Face repository named by the model identifier, at this commit.
    #[serde(rename = "mirai")]
    Registry {
        commit_hash: String,
    },
    #[serde(rename = "local")]
    Filesystem {
        path: String,
    },
}
