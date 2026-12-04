use std::{
    collections::HashMap,
    path::Path,
    sync::{Mutex, OnceLock},
};

use hanashi::chat::EncodingConfig;
use serde::{Deserialize, Serialize};
use shoji::types::{basic::ReasoningEffort, model::Model, session::chat::ChatModelCapabilities};

use crate::engine::{Engine, EngineError};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelScope {
    Chat,
    Classification,
    Decision,
    All,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "camelCase", rename_all_fields = "camelCase")]
pub enum ReasoningSupport {
    #[default]
    Unsupported,
    AlwaysOn,
    Toggle {
        default_effort: ReasoningEffort,
    },
    Levels {
        efforts: Vec<ReasoningEffort>,
        #[serde(skip_serializing_if = "Option::is_none")]
        default_effort: Option<ReasoningEffort>,
    },
}

impl ReasoningSupport {
    pub fn effective(
        &self,
        requested: Option<ReasoningEffort>,
    ) -> Option<ReasoningEffort> {
        match self {
            ReasoningSupport::Unsupported | ReasoningSupport::AlwaysOn => None,
            ReasoningSupport::Toggle {
                ..
            } => requested.filter(|effort| *effort == ReasoningEffort::Disabled),
            ReasoningSupport::Levels {
                efforts,
                ..
            } => requested.filter(|effort| *effort != ReasoningEffort::Default && efforts.contains(effort)),
        }
    }

    pub fn cheapest(&self) -> Option<ReasoningEffort> {
        match self {
            ReasoningSupport::Unsupported | ReasoningSupport::AlwaysOn => None,
            ReasoningSupport::Toggle {
                ..
            } => Some(ReasoningEffort::Disabled),
            ReasoningSupport::Levels {
                efforts,
                ..
            } => efforts.iter().copied().find(|effort| *effort != ReasoningEffort::Default),
        }
    }
}

const EFFORT_ORDER: [ReasoningEffort; 5] = [
    ReasoningEffort::Disabled,
    ReasoningEffort::Low,
    ReasoningEffort::Medium,
    ReasoningEffort::High,
    ReasoningEffort::XHigh,
];

#[derive(Clone)]
struct EncodingSupport {
    reasoning: ReasoningSupport,
    tools: bool,
}

static ENCODING_SUPPORT: OnceLock<Mutex<HashMap<String, Option<EncodingSupport>>>> = OnceLock::new();

fn encoding_support(model: &Model) -> Option<EncodingSupport> {
    let encoding = model.encoding.as_ref()?;
    let cache = ENCODING_SUPPORT.get_or_init(Default::default);
    if let Some(cached) = cache.lock().expect("encoding cache poisoned").get(&encoding.json) {
        return cached.clone();
    }
    let support = parse_encoding_support(&encoding.json);
    cache.lock().expect("encoding cache poisoned").insert(encoding.json.clone(), support.clone());
    support
}

fn parse_encoding_support(encoding_json: &str) -> Option<EncodingSupport> {
    let config = serde_json::from_str::<EncodingConfig>(encoding_json).ok()?;
    let capabilities = config.capabilities().ok()?;
    Some(EncodingSupport {
        reasoning: classify_reasoning_support(&capabilities, config.default_reasoning_effort().ok().flatten()),
        tools: capabilities.supports_tools,
    })
}

fn classify_reasoning_support(
    capabilities: &ChatModelCapabilities,
    default_effort: Option<ReasoningEffort>,
) -> ReasoningSupport {
    let has_levels = capabilities.reasoning_efforts.iter().any(|effort| {
        matches!(
            effort,
            ReasoningEffort::Low | ReasoningEffort::Medium | ReasoningEffort::High | ReasoningEffort::XHigh
        )
    });
    if !capabilities.supports_reasoning {
        ReasoningSupport::Unsupported
    } else if has_levels {
        let efforts: Vec<_> =
            EFFORT_ORDER.into_iter().filter(|effort| capabilities.reasoning_efforts.contains(effort)).collect();
        ReasoningSupport::Levels {
            default_effort: default_effort.filter(|effort| efforts.contains(effort)),
            efforts,
        }
    } else if capabilities.supports_disable_reasoning {
        if default_effort != Some(ReasoningEffort::Default)
            || !capabilities.reasoning_efforts.contains(&ReasoningEffort::Default)
        {
            ReasoningSupport::Levels {
                efforts: vec![ReasoningEffort::Disabled],
                default_effort: default_effort.filter(|effort| *effort == ReasoningEffort::Disabled),
            }
        } else {
            ReasoningSupport::Toggle {
                default_effort: ReasoningEffort::Default,
            }
        }
    } else {
        ReasoningSupport::AlwaysOn
    }
}

pub fn reasoning_support(model: &Model) -> ReasoningSupport {
    encoding_support(model).map(|support| support.reasoning).unwrap_or_default()
}

pub fn supports_tools(model: &Model) -> bool {
    encoding_support(model).is_some_and(|support| support.tools)
}

pub fn supports_vision(model: &Model) -> bool {
    model.is_vision_capable()
}

/// Chat metadata available without loading model weights or allocating a session.
#[bindings::export(Structure(Class))]
#[derive(Debug, Clone, PartialEq)]
pub struct ChatModelInfo {
    /// Architectural limit; absent before download or for models without a finite limit.
    pub context_length: Option<u32>,
    pub capabilities: ChatModelCapabilities,
    pub default_reasoning_effort: Option<ReasoningEffort>,
}

#[bindings::export(Implementation)]
impl Engine {
    /// Returns metadata for a Uzu chat model, including models not yet downloaded.
    /// Encoding capabilities come from the catalog; the context limit needs local configuration.
    /// Remote and non-chat models return `None`.
    #[bindings::export(Method)]
    pub async fn chat_model_info(
        &self,
        model: &Model,
    ) -> Result<Option<ChatModelInfo>, EngineError> {
        if !model.is_on_device()
            || !model.is_chat_capable()
            || !model.backends.iter().any(|backend| backend.identifier == "uzu")
        {
            return Ok(None);
        }
        let path = self.model_path(model).await;
        let encoding = model.encoding.clone();
        let encoding = encoding.ok_or_else(|| EngineError::ModelConfig {
            message: "Chat model has no supported encoding".into(),
        })?;
        let config: EncodingConfig = serde_json::from_str(&encoding.json).map_err(config_error)?;
        Ok(Some(ChatModelInfo {
            context_length: match path {
                Some(path) => {
                    uzu_engine::engine::resolve_model_context_length(Path::new(&path)).await.map_err(config_error)?
                },
                None => None,
            },
            capabilities: config.capabilities().map_err(config_error)?,
            default_reasoning_effort: config.default_reasoning_effort().map_err(config_error)?,
        }))
    }
}

fn config_error(error: impl std::fmt::Display) -> EngineError {
    EngineError::ModelConfig {
        message: error.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn support(json: &str) -> ReasoningSupport {
        let config: EncodingConfig = serde_json::from_str(json).unwrap();
        classify_reasoning_support(&config.capabilities().unwrap(), config.default_reasoning_effort().unwrap())
    }

    #[test]
    fn model_level_metadata_exposes_only_real_choices_and_actual_default() {
        assert_eq!(
            serde_json::to_value(support(r#"{"type":"hanashi","name":"qwen3.8"}"#)).unwrap(),
            serde_json::json!({"kind":"levels", "efforts":["disabled","low","medium","xhigh"], "defaultEffort":"xhigh"})
        );
        for encoding in ["hanashi", "harmony"] {
            assert_eq!(
                serde_json::to_value(support(&format!(r#"{{"type":"{encoding}","name":"gpt-oss"}}"#))).unwrap(),
                serde_json::json!({"kind":"levels", "efforts":["low","medium","high"], "defaultEffort":"medium"})
            );
        }
    }

    #[test]
    fn model_toggle_and_cheapest_modes_behave_consistently() {
        let toggle = support(r#"{"type":"hanashi","name":"qwen3.5"}"#);
        assert_eq!(
            serde_json::to_value(&toggle).unwrap(),
            serde_json::json!({"kind":"toggle", "defaultEffort":"default"})
        );
        assert_eq!(toggle.cheapest(), Some(ReasoningEffort::Disabled));
        assert_eq!(toggle.effective(Some(ReasoningEffort::Disabled)), Some(ReasoningEffort::Disabled));
        assert_eq!(toggle.effective(Some(ReasoningEffort::High)), None);
        assert_eq!(ReasoningSupport::AlwaysOn.cheapest(), None);
        assert_eq!(ReasoningSupport::Unsupported.cheapest(), None);
    }
}
