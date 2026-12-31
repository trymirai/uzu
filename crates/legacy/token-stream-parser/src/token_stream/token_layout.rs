use serde::{Deserialize, Serialize};

use crate::reduction::ReductionParserConfig;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TokenLayoutRules {
    #[default]
    Default,
    Inkling,
    Llama,
    Muse,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct TokenLayoutConfig {
    #[serde(default)]
    pub rules: TokenLayoutRules,
    #[serde(default)]
    pub reduction: Option<ReductionParserConfig>,
}
