use std::{
    collections::HashMap,
    sync::{Mutex, OnceLock},
};

use hanashi::chat::EncodingConfig;
use shoji::types::model::Model;

use crate::engine::{EncodingSupportError, ReasoningSupport};

static CACHE: OnceLock<Mutex<HashMap<String, EncodingSupport>>> = OnceLock::new();

#[derive(Debug, Clone, PartialEq)]
pub struct EncodingSupport {
    pub reasoning: ReasoningSupport,
    pub tools: bool,
}

impl EncodingSupport {
    pub fn for_model(model: &Model) -> Result<Option<Self>, EncodingSupportError> {
        let Some(encoding) = model.encoding.as_ref() else {
            return Ok(None);
        };
        let cache = CACHE.get_or_init(Default::default);
        if let Some(cached) = cache.lock().expect("encoding cache poisoned").get(&encoding.json) {
            return Ok(Some(cached.clone()));
        }
        let config: EncodingConfig = serde_json::from_str(&encoding.json)?;
        let capabilities = config.capabilities()?;
        let support = Self {
            reasoning: ReasoningSupport::new(&capabilities, config.default_reasoning_effort()?),
            tools: capabilities.supports_tools,
        };
        cache.lock().expect("encoding cache poisoned").insert(encoding.json.clone(), support.clone());
        Ok(Some(support))
    }
}
