use std::sync::Arc;

use crate::{
    backends::common::{
        Backend, BufferMut, gpu_types::hadamard_order::HADAMARD_TRANSFORM_BLOCK_SIZE, kernel::ActivationTransform,
    },
    encodable_block::draft::common::DATA_TYPE,
};

pub struct HiddenUnrotation<B: Backend> {
    factors: Arc<B::GlobalGpuBuffer>,
    transform: ActivationTransform<B>,
}

impl<B: Backend> HiddenUnrotation<B> {
    pub fn new(
        factors: Arc<B::GlobalGpuBuffer>,
        context: &B::Context,
    ) -> Result<Self, B::Error> {
        Ok(Self {
            factors,
            transform: ActivationTransform::output_rht(context, DATA_TYPE, None, HADAMARD_TRANSFORM_BLOCK_SIZE, true)?,
        })
    }

    pub fn encode(
        &self,
        hidden: impl BufferMut<B>,
        rows: u32,
        model_dim: u32,
        command_buffer: &mut B::Encoder,
    ) {
        self.transform.encode_fp_in_place(hidden, Some(&*self.factors), None, rows, model_dim, command_buffer);
    }
}
