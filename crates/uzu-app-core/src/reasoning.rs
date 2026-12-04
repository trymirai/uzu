use serde::{Deserialize, Serialize};
use shoji::types::{basic::ReasoningEffort, model::Model};
pub use uzu::engine::ReasoningSupport;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct ThinkingPreference {
    pub level: ReasoningEffort,
    pub enabled: bool,
}

impl Default for ThinkingPreference {
    fn default() -> Self {
        Self {
            level: ReasoningEffort::Default,
            enabled: true,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ReasoningOption {
    pub effort: ReasoningEffort,
    pub label: &'static str,
}

pub fn model_reasoning_support(model: &Model) -> ReasoningSupport {
    uzu::engine::reasoning_support(model)
}

pub fn model_supports_tools(model: &Model) -> bool {
    uzu::engine::supports_tools(model)
}

pub fn model_supports_vision(model: &Model) -> bool {
    uzu::engine::supports_vision(model)
}

pub fn effort_label(effort: ReasoningEffort) -> &'static str {
    match effort {
        ReasoningEffort::Disabled => "Off",
        ReasoningEffort::Default => "On",
        ReasoningEffort::Low => "Low",
        ReasoningEffort::Medium => "Medium",
        ReasoningEffort::High => "High",
        ReasoningEffort::XHigh => "Extra High",
    }
}

pub fn reasoning_options(support: &ReasoningSupport) -> Vec<ReasoningOption> {
    match support {
        ReasoningSupport::Unsupported | ReasoningSupport::AlwaysOn => Vec::new(),
        ReasoningSupport::Toggle {
            ..
        } => vec![
            ReasoningOption {
                effort: ReasoningEffort::Disabled,
                label: "Off",
            },
            ReasoningOption {
                effort: ReasoningEffort::Default,
                label: "On",
            },
        ],
        ReasoningSupport::Levels {
            efforts,
            ..
        } => efforts
            .iter()
            .copied()
            .map(|effort| ReasoningOption {
                effort,
                label: effort_label(effort),
            })
            .collect(),
    }
}

pub fn is_reasoning_adjustable(support: &ReasoningSupport) -> bool {
    matches!(support, ReasoningSupport::Toggle { .. } | ReasoningSupport::Levels { .. })
}

pub fn resolve_requested_effort(
    support: &ReasoningSupport,
    requested: Option<ReasoningEffort>,
) -> Option<ReasoningEffort> {
    support.effective(requested)
}

pub fn parse_reasoning_effort(raw: &str) -> Option<ReasoningEffort> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "disabled" | "off" => Some(ReasoningEffort::Disabled),
        "default" | "on" => Some(ReasoningEffort::Default),
        "low" => Some(ReasoningEffort::Low),
        "medium" => Some(ReasoningEffort::Medium),
        "high" => Some(ReasoningEffort::High),
        "xhigh" | "extra_high" | "extra-high" => Some(ReasoningEffort::XHigh),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use shoji::types::basic::ReasoningEffort;

    use crate::reasoning::{ReasoningSupport, is_reasoning_adjustable, parse_reasoning_effort, reasoning_options};

    #[test]
    fn toggle_and_levels_produce_expected_ui_options() {
        let toggle = ReasoningSupport::Toggle {
            default_effort: ReasoningEffort::Default,
        };
        assert_eq!(reasoning_options(&toggle).len(), 2);
        assert!(is_reasoning_adjustable(&toggle));

        let levels = ReasoningSupport::Levels {
            efforts: vec![ReasoningEffort::Low, ReasoningEffort::Medium, ReasoningEffort::High],
            default_effort: Some(ReasoningEffort::Medium),
        };
        assert_eq!(reasoning_options(&levels).len(), 3);
        assert_eq!(levels.cheapest(), Some(ReasoningEffort::Low));
        assert_eq!(parse_reasoning_effort("xhigh"), Some(ReasoningEffort::XHigh));
    }
}
