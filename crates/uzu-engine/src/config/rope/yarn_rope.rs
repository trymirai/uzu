use uzu_engine_macros::uzu_config;

#[uzu_config(super::RoPEConfig)]
pub struct YARNRoPEConfig {
    pub scaling_factor: f32,
    pub original_context_length: u32,
    pub beta_fast: f32,
    pub beta_slow: f32,
    pub truncate: bool,
    #[serde(default)]
    pub frequency_pairs_per_axis: Option<[u32; 3]>,
}
