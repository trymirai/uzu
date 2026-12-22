use std::{
    fmt::{self, Display},
    str::FromStr,
};

use serde::{Deserialize, Serialize};

/// Where a registry model's repository is hosted.
#[mirai_bindings::export(Enumeration)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum RegistryProvider {
    #[default]
    #[serde(rename = "huggingface")]
    HuggingFace,
    #[serde(rename = "modelscope")]
    ModelScope,
}

impl FromStr for RegistryProvider {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "huggingface" => Ok(Self::HuggingFace),
            "modelscope" => Ok(Self::ModelScope),
            other => Err(format!("unknown registry provider: {other}")),
        }
    }
}

impl Display for RegistryProvider {
    fn fmt(
        &self,
        formatter: &mut fmt::Formatter<'_>,
    ) -> fmt::Result {
        let name = match self {
            Self::HuggingFace => "huggingface",
            Self::ModelScope => "modelscope",
        };
        formatter.write_str(name)
    }
}
