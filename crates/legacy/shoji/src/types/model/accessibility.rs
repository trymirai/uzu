use serde::{Deserialize, Serialize};

use crate::types::model::ModelSource;

#[mirai_bindings::export(Enumeration)]
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ModelAccessibility {
    #[serde(rename = "local")]
    OnDevice {
        #[serde(rename = "reference")]
        source: ModelSource,
    },
    Remote {},
}
