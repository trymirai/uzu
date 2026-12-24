use uzu_engine_macros::uzu_config_abstract;

use crate::config::{AnyDraftAdapterConfig, confidence_head::ConfidenceHeadConfig};

pub mod dflare;
pub mod dflash;

#[uzu_config_abstract(dflash::DFlashSpeculatorConfig, dflare::DFlareSpeculatorConfig)]
pub struct SpeculatorConfig {
    pub adapter_config: Option<AnyDraftAdapterConfig>,
    #[serde(default)]
    pub confidence_head_config: Option<ConfidenceHeadConfig>,
}
