#[cfg(any(backend = "webgpu", backend = "cpu", backend = "vulkan"))]
use crate::backends::common::kernel::Unsupported;
use crate::backends::common::{
    Backend,
    gpu_types::{activation_type::ActivationType, moe::MoeWeights},
    kernel::matmul::TailBitingEncoding,
};

#[derive(Debug, Clone, Copy)]
pub struct LatentMoeShape {
    pub model_dim: u32,
    pub latent_dim: u32,
    pub num_experts: u32,
    pub num_active_experts: u32,
    pub weight_scale: f32,
    pub activation: ActivationType,
    pub activation_alpha: f32,
}

/// Routes on `shortcut` and runs the chosen experts on `latent`: `sum(score * down(activation(up(latent))))`.
pub trait LatentMoeKernel<B: Backend>: Sized + Send + Sync {
    /// Width of an expert's hidden layer.
    const HIDDEN_DIM: u32 = 4096;

    fn new(
        context: &B::Context,
        shape: LatentMoeShape,
        up_encodings: &[TailBitingEncoding],
        down_encodings: &[TailBitingEncoding],
    ) -> Result<Self, B::Error>;

    fn prepare_router(
        &self,
        router: B::GlobalGpuBuffer,
        context: &B::Context,
    ) -> impl Future<Output = Result<B::GlobalGpuBuffer, B::Error>> + Send;

    fn encode(
        &self,
        shortcut: &B::ScratchBuffer,
        latent: &B::ScratchBuffer,
        weights: MoeWeights<'_, B>,
        batch_dim: u32,
        command_buffer: &mut B::Encoder,
    ) -> Result<B::ScratchBuffer, B::Error>;
}

#[cfg(any(backend = "webgpu", backend = "cpu", backend = "vulkan"))]
impl<B: Backend> LatentMoeKernel<B> for Unsupported<B> {
    fn new(
        _context: &B::Context,
        _shape: LatentMoeShape,
        _up_encodings: &[TailBitingEncoding],
        _down_encodings: &[TailBitingEncoding],
    ) -> Result<Self, B::Error> {
        unimplemented!("latent mixture of experts only runs on Metal")
    }

    fn prepare_router(
        &self,
        _router: B::GlobalGpuBuffer,
        _context: &B::Context,
    ) -> impl Future<Output = Result<B::GlobalGpuBuffer, B::Error>> + Send {
        std::future::pending()
    }

    fn encode(
        &self,
        _shortcut: &B::ScratchBuffer,
        _latent: &B::ScratchBuffer,
        _weights: MoeWeights<'_, B>,
        _batch_dim: u32,
        _command_buffer: &mut B::Encoder,
    ) -> Result<B::ScratchBuffer, B::Error> {
        match self.never {}
    }
}
