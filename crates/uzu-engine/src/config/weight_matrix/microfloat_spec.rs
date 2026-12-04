use uzu_engine_macros::uzu_config;

use crate::config::weight_matrix::Layout;

#[uzu_config]
#[serde(rename_all = "lowercase")]
pub enum MicrofloatScaleMode {
    Nvfp4,
    Mxfp4,
}

#[uzu_config(super::WeightMatrixSpec)]
pub struct MicrofloatSpec {
    pub bits: u32,
    pub group_size: u32,
    pub scale_mode: MicrofloatScaleMode,
    pub layout: Layout,
}
