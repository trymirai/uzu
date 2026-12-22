use uzu_engine_macros::uzu_config_abstract;

pub mod dense_mlp;
pub mod latent_mixture_of_experts;
pub mod mixture_of_experts;
pub mod plain_mlp;
pub mod routing_function;
pub mod ungated_mlp;

#[uzu_config_abstract(
    dense_mlp::DenseMLPConfig,
    plain_mlp::PlainMLPConfig,
    mixture_of_experts::MixtureOfExpertsConfig,
    latent_mixture_of_experts::LatentMixtureOfExpertsConfig
)]
pub struct MLPConfig;
