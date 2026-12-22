use uzu_engine_macros::uzu_config;

use crate::config::{
    activation::AnyActivation, mlp::routing_function::AnyRoutingFunction, normalization::NormalizationConfig,
};

/// One shared expert on the sublayer input, plus routed experts that work on a narrow projection of the shortcut: the
/// residual streams as they were before this layer's mixer.
#[uzu_config(super::MLPConfig)]
pub struct LatentMixtureOfExpertsConfig {
    pub activation: AnyActivation,
    pub routing_function: AnyRoutingFunction,
    pub num_routed_experts: u32,
    pub num_active_routed_experts: u32,
    pub expert_hidden_dim: u32,
    pub latent_dim: u32,
    pub shared_hidden_dim: u32,
    pub shortcut_norm_config: NormalizationConfig,
    pub latent_norm_config: NormalizationConfig,
}
