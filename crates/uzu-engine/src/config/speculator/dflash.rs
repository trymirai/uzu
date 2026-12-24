use uzu_engine_macros::uzu_config;

use crate::config::dflash::DFlashDraftConfig;

#[uzu_config(super::SpeculatorConfig)]
pub struct DFlashSpeculatorConfig {
    pub draft_config: DFlashDraftConfig,
}
