use crate::backends::common::{
    Backend, BufferMut, BufferRef, Encoder,
    gpu_types::gated_residual::{GatedResidualReadWeights, GatedResidualWeightsFormat},
};

pub struct GatedResidualPendingWrite<G, U> {
    pub write_gates: G,
    pub update: U,
}

pub trait GatedResidualReadKernel<B: Backend>: Sized + Send + Sync {
    fn new(
        context: &B::Context,
        model_dim: u32,
        stream_count: u32,
        low_rank_dim: u32,
        norm_epsilon: f32,
        norm_scale_offset: f32,
        has_write_gate: bool,
        has_output_rht: bool,
        weights_format: GatedResidualWeightsFormat,
    ) -> Result<Self, B::Error>;

    fn prepare_weights(
        &self,
        _down_weights: &mut B::GlobalGpuBuffer,
        _up_weights: &mut B::GlobalGpuBuffer,
        _context: &B::Context,
    ) -> impl Future<Output = Result<(), B::Error>> + Send {
        std::future::ready(Ok(()))
    }

    fn encode(
        &self,
        stream: impl BufferMut<B>,
        pending_write: Option<GatedResidualPendingWrite<impl BufferRef<B>, impl BufferRef<B>>>,
        batch_dim: u32,
        weights: GatedResidualReadWeights<'_, B>,
        output: &mut B::ScratchBuffer,
        write_gates: Option<&mut B::ScratchBuffer>,
        command_buffer: &mut Encoder<B>,
    ) -> Result<(), B::Error>;
}
