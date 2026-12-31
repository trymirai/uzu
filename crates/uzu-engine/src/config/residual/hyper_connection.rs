use uzu_engine_macros::uzu_config;

/// Sublayers without a [`HyperConnectionConfig`] are plain additive residuals.
#[uzu_config(super::ResidualConfig)]
pub struct HyperConnectionResidualConfig {
    pub stream_count: u32,
    pub sinkhorn_iterations: u32,
}

#[uzu_config(super::ConnectionConfig)]
pub struct HyperConnectionConfig {
    /// Copies the single residual into every stream before this sublayer.
    pub opens_streams: bool,
    /// Averages the streams into a single residual after this sublayer.
    pub closes_streams: bool,
}
