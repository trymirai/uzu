use serde::{Deserialize, Serialize};

use crate::types::basic::Metadata;

#[mirai_bindings::export(Structure(Class))]
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct ModelRegistry {
    #[serde(rename = "id")]
    pub identifier: String,
    pub metadata: Metadata,
}

#[mirai_bindings::export(Implementation)]
impl ModelRegistry {
    #[mirai_bindings::export(Method(Getter))]
    pub fn name(&self) -> String {
        self.metadata.name.clone()
    }
}
