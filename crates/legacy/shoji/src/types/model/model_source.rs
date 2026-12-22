use serde::{Deserialize, Serialize};

use crate::types::model::RegistryProvider;

#[mirai_bindings::export(Enumeration)]
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ModelSource {
    /// The repository named by the model identifier, at this commit.
    #[serde(rename = "mirai")]
    Registry {
        commit_hash: String,
        #[serde(default)]
        provider: RegistryProvider,
    },
    #[serde(rename = "local")]
    Filesystem {
        path: String,
    },
}
