use serde::{Deserialize, Serialize};

use crate::types::basic::Value;

#[mirai_bindings::export(Structure(Class))]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct ToolFunction {
    pub name: String,
    pub description: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parameters: Option<Value>,
    #[serde(rename = "return", skip_serializing_if = "Option::is_none")]
    pub return_definition: Option<Value>,
}
