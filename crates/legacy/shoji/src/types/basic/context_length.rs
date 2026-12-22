use serde::{Deserialize, Serialize};

#[mirai_bindings::export(Enumeration)]
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ContextLength {
    Default {},
    Maximal {},
    Custom {
        length: i64,
    },
}

impl Default for ContextLength {
    fn default() -> Self {
        ContextLength::Default {}
    }
}
