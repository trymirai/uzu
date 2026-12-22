use serde::{Deserialize, Serialize};

use crate::types::basic::Metadata;

#[mirai_bindings::export(Structure(Class))]
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct ModelVendor {
    #[serde(rename = "id")]
    pub identifier: String,
    pub metadata: Metadata,
}

#[mirai_bindings::export(Implementation)]
impl ModelVendor {
    #[mirai_bindings::export(Method(Getter))]
    pub fn name(&self) -> String {
        self.metadata.name.clone()
    }
}
