use uzu_engine_macros::uzu_config;

/// Linear attention whose state takes several delta-rule updates per token before it is read once.
#[uzu_config(super::TokenMixerConfig)]
pub struct GatedDeltaProductConfig {
    pub num_heads: u32,
    pub head_dim: u32,
    pub value_head_dim: u32,
    pub householder_steps: u32,
    pub kernel_size: u32,
    pub norm_epsilon: f32,
}
