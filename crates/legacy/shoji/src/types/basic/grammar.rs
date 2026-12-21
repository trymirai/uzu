use serde::{Deserialize, Serialize};

#[mirai_bindings::export(Enumeration)]
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Grammar {
    JsonAny {},
    JsonSchema {
        schema: String,
    },
    Regex {
        pattern: String,
    },
}
