use uzu_engine_macros::uzu_config;

use crate::config::mtp::MtpDraftConfig;

#[uzu_config(super::SpeculatorConfig)]
pub struct MtpSpeculatorConfig {
    pub draft_config: MtpDraftConfig,
}
