use serde::Serialize;
use shoji::types::{basic::ReasoningEffort, session::chat::ChatModelCapabilities};

const EFFORT_ORDER: [ReasoningEffort; 5] = [
    ReasoningEffort::Disabled,
    ReasoningEffort::Low,
    ReasoningEffort::Medium,
    ReasoningEffort::High,
    ReasoningEffort::XHigh,
];

#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(tag = "kind", rename_all = "camelCase", rename_all_fields = "camelCase")]
pub enum ReasoningSupport {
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
    pub fn new(
        capabilities: &ChatModelCapabilities,
        default_effort: Option<ReasoningEffort>,
    ) -> Self {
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
        } else if !capabilities.supports_disable_reasoning {
            ReasoningSupport::AlwaysOn
        } else if default_effort == Some(ReasoningEffort::Default)
            && capabilities.reasoning_efforts.contains(&ReasoningEffort::Default)
        {
            ReasoningSupport::Toggle {
                default_effort: ReasoningEffort::Default,
            }
        } else {
            ReasoningSupport::Levels {
                efforts: vec![ReasoningEffort::Disabled],
                default_effort: default_effort.filter(|effort| *effort == ReasoningEffort::Disabled),
            }
        }
    }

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
