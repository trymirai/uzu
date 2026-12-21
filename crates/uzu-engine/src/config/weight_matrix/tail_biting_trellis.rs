use uzu_engine_macros::uzu_config;

#[uzu_config(super::WeightMatrixSpec)]
pub struct TailBitingTrellisSpec {
    pub bits_per_weight: Box<[f32]>,
    pub code_scales: Box<[f32]>,
}
