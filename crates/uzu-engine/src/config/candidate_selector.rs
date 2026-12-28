use uzu_engine_macros::uzu_config;

use crate::config::linear::LinearConfig;

#[uzu_config(super::DraftAdapterConfig)]
pub struct CandidateSelectorConfig {
    pub model_dim: u32,
    pub vocab_size: u32,
    pub rank: u32,
    pub candidate_pool_size: u32,
    pub projection_config: LinearConfig,
}
