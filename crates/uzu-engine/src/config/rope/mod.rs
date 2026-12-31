use uzu_engine_macros::uzu_config_abstract;

pub mod linear_scaling_rope;
pub mod llama_rope;
pub mod longrope;
pub mod multimodal_rope;
pub mod unscaled_rope;
pub mod yarn_rope;

#[uzu_config_abstract(
    unscaled_rope::UnscaledRoPEConfig,
    llama_rope::LlamaRoPEConfig,
    yarn_rope::YARNRoPEConfig,
    linear_scaling_rope::LinearScalingRoPEConfig,
    longrope::LongRoPEConfig,
    multimodal_rope::MultimodalRoPEConfig
)]
pub struct RoPEConfig {
    pub base: f32,
    pub max_sequence_length: u32,
    pub head_dim: u32,
}

impl AnyRoPEConfig {
    /// Pairs rotated by the position, row and column of an image cell, `None` if every pair rotates by the position
    pub fn frequency_pairs_per_axis(&self) -> Option<[u32; 3]> {
        match self {
            Self::MultimodalRoPEConfig(config) => Some(config.frequency_pairs_per_axis),
            Self::YARNRoPEConfig(config) => config.frequency_pairs_per_axis,
            _ => None,
        }
    }
}
