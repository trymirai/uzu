use serde::{Deserialize, Serialize};
use shoji::types::basic::{SamplingMethod, SamplingParameters, SamplingPolicy};

pub const TEMPERATURE_MIN: f64 = 0.05;
pub const TOP_P_MIN: f64 = 0.05;
pub const DEFAULT_SUFFIX_REPETITION_LENGTH: i64 = 32;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SamplingMode {
    #[default]
    ModelDefault,
    Greedy,
    Stochastic,
}

impl SamplingMode {
    pub const ALL: [SamplingMode; 3] = [Self::ModelDefault, Self::Greedy, Self::Stochastic];

    pub fn label(self) -> &'static str {
        match self {
            Self::ModelDefault => "model default",
            Self::Greedy => "greedy",
            Self::Stochastic => "stochastic",
        }
    }

    pub fn next(self) -> Self {
        let index = Self::ALL.iter().position(|mode| *mode == self).unwrap_or(0);
        Self::ALL[(index + 1) % Self::ALL.len()]
    }

    pub fn previous(self) -> Self {
        let index = Self::ALL.iter().position(|mode| *mode == self).unwrap_or(0);
        Self::ALL[(index + Self::ALL.len() - 1) % Self::ALL.len()]
    }
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(tag = "type", rename_all_fields = "camelCase")]
pub enum SamplingPolicyPayload {
    #[default]
    Default,
    #[serde(alias = "Argmax")]
    Greedy,
    Stochastic {
        #[serde(default)]
        temperature: Option<f64>,
        #[serde(default)]
        top_k: Option<i64>,
        #[serde(default)]
        top_p: Option<f64>,
        #[serde(default)]
        min_p: Option<f64>,
        #[serde(default)]
        repetition_penalty: Option<f64>,
        #[serde(default)]
        suffix_repetition_length: Option<i64>,
    },
}

impl SamplingPolicyPayload {
    pub fn normalized(self) -> Self {
        match self {
            Self::Stochastic {
                temperature: Some(temperature),
                ..
            } if temperature <= 0.0 => Self::Greedy,
            Self::Stochastic {
                top_p: Some(top_p),
                ..
            } if top_p <= 0.0 => Self::Greedy,
            other => other,
        }
    }

    pub fn to_shoji_policy(&self) -> SamplingPolicy {
        match self.clone().normalized() {
            Self::Default => SamplingPolicy::Default {},
            Self::Greedy => SamplingPolicy::Custom {
                method: SamplingMethod::Greedy {},
            },
            Self::Stochastic {
                temperature,
                top_k,
                top_p,
                min_p,
                repetition_penalty,
                suffix_repetition_length,
            } => SamplingPolicy::Custom {
                method: SamplingMethod::Stochastic {
                    temperature,
                    top_k,
                    top_p,
                    min_p,
                    repetition_penalty,
                    // uzu panics on repetition penalty without positive suffix length.
                    suffix_repetition_length: repetition_penalty.map(|_| {
                        suffix_repetition_length.filter(|v| *v > 0).unwrap_or(DEFAULT_SUFFIX_REPETITION_LENGTH)
                    }),
                },
            },
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all_fields = "camelCase")]
pub enum SamplingDefaultsView {
    Greedy,
    Stochastic {
        temperature: Option<f64>,
        top_k: Option<i64>,
        top_p: Option<f64>,
        min_p: Option<f64>,
        repetition_penalty: Option<f64>,
        suffix_repetition_length: Option<i64>,
    },
}

impl From<SamplingMethod> for SamplingDefaultsView {
    fn from(method: SamplingMethod) -> Self {
        match method {
            SamplingMethod::Greedy {} => Self::Greedy,
            SamplingMethod::Stochastic {
                temperature,
                top_k,
                top_p,
                min_p,
                repetition_penalty,
                suffix_repetition_length,
            } => Self::Stochastic {
                temperature,
                top_k,
                top_p,
                min_p,
                repetition_penalty,
                suffix_repetition_length,
            },
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelParams {
    pub sampling: SamplingPolicyPayload,
    #[serde(default)]
    pub reasoning_effort: Option<shoji::types::basic::ReasoningEffort>,
    #[serde(default)]
    pub model_chat_naming_enabled: Option<bool>,
    #[serde(default)]
    pub date_time_tool_enabled: Option<bool>,
    #[serde(default)]
    pub chart_tool_enabled: Option<bool>,
}

impl Default for ModelParams {
    fn default() -> Self {
        Self {
            sampling: SamplingPolicyPayload::Default,
            reasoning_effort: None,
            model_chat_naming_enabled: None,
            date_time_tool_enabled: None,
            chart_tool_enabled: None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct SamplingPreferences {
    pub mode: SamplingMode,
    pub temperature_enabled: bool,
    pub temperature: f64,
    pub top_k_enabled: bool,
    pub top_k: i64,
    pub top_p_enabled: bool,
    pub top_p: f64,
    pub min_p_enabled: bool,
    pub min_p: f64,
    pub repetition_penalty_enabled: bool,
    pub repetition_penalty: f64,
    pub suffix_repetition_length: i64,
}

impl SamplingPreferences {
    pub fn suffix_repetition_length_enabled(&self) -> bool {
        self.repetition_penalty_enabled
    }

    pub fn suffix_repetition_length_disable(&mut self) {
        self.repetition_penalty_enabled = false;
    }

    pub fn policy(&self) -> SamplingPolicy {
        match self.mode {
            SamplingMode::ModelDefault => SamplingPolicy::Default {},
            SamplingMode::Greedy => SamplingPolicy::Custom {
                method: SamplingMethod::Greedy {},
            },
            SamplingMode::Stochastic => SamplingPolicy::Custom {
                method: SamplingMethod::Stochastic {
                    temperature: self.temperature_enabled.then_some(self.temperature),
                    top_k: self.top_k_enabled.then_some(self.top_k),
                    top_p: self.top_p_enabled.then_some(self.top_p),
                    min_p: self.min_p_enabled.then_some(self.min_p),
                    repetition_penalty: self.repetition_penalty_enabled.then_some(self.repetition_penalty),
                    suffix_repetition_length: self.repetition_penalty_enabled.then_some(
                        if self.suffix_repetition_length > 0 {
                            self.suffix_repetition_length
                        } else {
                            DEFAULT_SUFFIX_REPETITION_LENGTH
                        },
                    ),
                },
            },
        }
    }

    pub fn summary(&self) -> String {
        match self.mode {
            SamplingMode::ModelDefault => "default".to_string(),
            SamplingMode::Greedy => "greedy".to_string(),
            SamplingMode::Stochastic => {
                let mut parts = Vec::new();
                if self.temperature_enabled {
                    parts.push(format!("temp {:.2}", self.temperature));
                }
                if self.top_k_enabled {
                    parts.push(format!("top-k {}", self.top_k));
                }
                if self.top_p_enabled {
                    parts.push(format!("top-p {:.2}", self.top_p));
                }
                if self.min_p_enabled {
                    parts.push(format!("min-p {:.2}", self.min_p));
                }
                if self.repetition_penalty_enabled {
                    parts.push(format!("repetition penalty {:.2}", self.repetition_penalty));
                }
                if self.suffix_repetition_length_enabled() {
                    parts.push(format!("suffix repetition length {}", self.suffix_repetition_length));
                }
                if parts.is_empty() {
                    "stochastic".to_string()
                } else {
                    parts.join(", ")
                }
            },
        }
    }
}

pub fn sampling_parameters_summary(params: &SamplingParameters) -> String {
    let mut parts = Vec::new();
    if let Some(value) = params.temperature {
        parts.push(format!("temp {value:.2}"));
    }
    if let Some(value) = params.top_k {
        parts.push(format!("top-k {value}"));
    }
    if let Some(value) = params.top_p {
        parts.push(format!("top-p {value:.2}"));
    }
    if let Some(value) = params.min_p {
        parts.push(format!("min-p {value:.2}"));
    }
    if let Some(value) = params.repetition_penalty {
        parts.push(format!("repetition penalty {value:.2}"));
    }
    if let Some(value) = params.suffix_repetition_length {
        parts.push(format!("suffix repetition length {value}"));
    }
    if parts.is_empty() {
        "model defaults".to_string()
    } else {
        parts.join(", ")
    }
}

#[cfg(test)]
mod tests {
    use shoji::types::basic::{SamplingMethod, SamplingPolicy};

    use crate::sampling::{DEFAULT_SUFFIX_REPETITION_LENGTH, SamplingPolicyPayload};

    #[test]
    fn zero_temperature_or_argmax_normalizes_to_greedy() {
        let argmax: SamplingPolicyPayload = serde_json::from_str(r#"{"type":"Argmax"}"#).unwrap();
        assert_eq!(argmax, SamplingPolicyPayload::Greedy);

        let zero = SamplingPolicyPayload::Stochastic {
            temperature: Some(0.0),
            top_k: Some(40),
            top_p: None,
            min_p: None,
            repetition_penalty: None,
            suffix_repetition_length: None,
        };
        assert!(matches!(
            zero.to_shoji_policy(),
            SamplingPolicy::Custom {
                method: SamplingMethod::Greedy {}
            }
        ));
    }

    #[test]
    fn repetition_penalty_populates_default_suffix_length() {
        let stochastic = SamplingPolicyPayload::Stochastic {
            temperature: Some(0.7),
            top_k: None,
            top_p: None,
            min_p: None,
            repetition_penalty: Some(1.1),
            suffix_repetition_length: Some(0),
        };
        match stochastic.to_shoji_policy() {
            SamplingPolicy::Custom {
                method:
                    SamplingMethod::Stochastic {
                        suffix_repetition_length,
                        ..
                    },
            } => assert_eq!(suffix_repetition_length, Some(DEFAULT_SUFFIX_REPETITION_LENGTH)),
            other => panic!("unexpected policy: {other:?}"),
        }
    }
}
