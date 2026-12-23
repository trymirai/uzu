use serde::{Deserialize, Serialize};

use crate::types::session::classification::ClassificationRole;

#[mirai_bindings::export(Structure(Class))]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct ClassificationMessage {
    pub role: ClassificationRole,
    pub content: String,
}

impl ClassificationMessage {
    pub fn new(
        role: ClassificationRole,
        content: String,
    ) -> Self {
        Self {
            role,
            content,
        }
    }
}

#[mirai_bindings::export(Implementation)]
impl ClassificationMessage {
    #[mirai_bindings::export(Method(Factory))]
    pub fn user(content: String) -> Self {
        Self::new(ClassificationRole::User, content)
    }

    #[mirai_bindings::export(Method(Factory))]
    pub fn assistant(content: String) -> Self {
        Self::new(ClassificationRole::Assistant, content)
    }
}
