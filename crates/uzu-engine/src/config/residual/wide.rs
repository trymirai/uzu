use uzu_engine_macros::uzu_config;

/// Parallel residual streams mixed by learned per-stream scalars.
#[uzu_config(super::ResidualConfig)]
pub struct WideResidualConfig {
    pub stream_count: u32,
}
