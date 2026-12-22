use serde::{Deserialize, Serialize};

use crate::types::basic::{ContextLength, SamplingSeed};

#[mirai_bindings::export(Structure(Class))]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct ChatConfig {
    pub context_length: ContextLength,
    pub sampling_seed: SamplingSeed,
}

#[mirai_bindings::export(Implementation)]
impl ChatConfig {
    #[mirai_bindings::export(Method(Factory))]
    pub fn create() -> Self {
        Self::default()
    }
}

#[mirai_bindings::export(Implementation)]
impl ChatConfig {
    #[mirai_bindings::export(Method)]
    pub fn with_context_length(
        &self,
        context_length: ContextLength,
    ) -> Self {
        Self {
            context_length,
            ..self.clone()
        }
    }

    #[mirai_bindings::export(Method)]
    pub fn with_sampling_seed(
        &self,
        sampling_seed: SamplingSeed,
    ) -> Self {
        Self {
            sampling_seed,
            ..self.clone()
        }
    }
}
