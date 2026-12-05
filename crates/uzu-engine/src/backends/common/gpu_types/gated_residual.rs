use uzu_engine_macros::gpu_type;

use crate::backends::common::Backend;

#[gpu_type]
pub struct GatedResidualReadWeights<'a, B: Backend> {
    #[buffer(type = f32)]
    pub norm_scales: &'a B::GlobalGpuBuffer,
    #[buffer(type = bf16)]
    pub down_weights: &'a B::GlobalGpuBuffer,
    #[buffer(type = bf16)]
    pub up_weights: &'a B::GlobalGpuBuffer,
    #[buffer(type = bf16)]
    pub injection_weights: Option<&'a B::GlobalGpuBuffer>,
    #[buffer(type = i32)]
    pub mix_rht_signs: Option<&'a B::GlobalGpuBuffer>,
}

impl<B: Backend> Clone for GatedResidualReadWeights<'_, B> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<B: Backend> Copy for GatedResidualReadWeights<'_, B> {}
