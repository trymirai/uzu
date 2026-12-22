use serde::{Deserialize, Serialize};

use crate::types::basic::Metadata;

#[mirai_bindings::export(Structure(Class))]
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct ModelProperties {
    #[serde(rename = "id")]
    pub identifier: String,
    pub size: i64,
    pub version: Option<String>,
    pub metadata: Metadata,
}

#[mirai_bindings::export(Implementation)]
impl ModelProperties {
    #[mirai_bindings::export(Method(Getter))]
    pub fn name(&self) -> String {
        self.metadata.name.clone()
    }
}
