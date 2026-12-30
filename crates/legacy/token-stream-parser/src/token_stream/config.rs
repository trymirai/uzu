use json_transform::TransformSchema;
use serde::{Deserialize, Serialize};

use crate::{framing::FramingParserConfig, reduction::ReductionParserConfig};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TokenLayoutConfig {
    #[default]
    Default,
    Muse,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TokenStreamParserConfig {
    #[serde(default)]
    pub framing: Option<FramingParserConfig>,
    pub reduction: ReductionParserConfig,
    pub transformation: TransformSchema,
    #[serde(default)]
    pub token_layout_config: TokenLayoutConfig,
}

impl TokenStreamParserConfig {
    pub fn framing_config(&self) -> FramingParserConfig {
        self.framing.clone().unwrap_or_else(|| FramingParserConfig {
            tokens: self.reduction.collect_framing_tokens(),
        })
    }
}
