use serde::{Deserialize, Serialize};

use crate::types::basic::ToolFunction;

#[mirai_bindings::export(Enumeration)]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ToolDescription {
    Function {
        #[serde(rename = "function")]
        tool_function: ToolFunction,
    },
}
