use uzu_engine_macros::uzu_config_abstract;

pub mod additive;
pub mod block_attention;
pub mod gated;
pub mod hyper_connection;

#[uzu_config_abstract(
    additive::AdditiveResidualConfig,
    gated::GatedResidualConfig,
    block_attention::BlockAttnResConfig,
    hyper_connection::HyperConnectionResidualConfig
)]
pub struct ResidualConfig;

#[uzu_config_abstract(
    block_attention::AttnResReadConfig,
    block_attention::AttnResQKVReadConfig,
    hyper_connection::HyperConnectionConfig
)]
pub struct ConnectionConfig;
