use crate::backends::common::{
    Backend, BufferMut, BufferRef, CommandBuffer, Kernels, gpu_types::gated_residual::GatedResidualReadWeights,
};

pub trait GatedResidualReadKernel: Sized + Send + Sync {
    type Backend: Backend<Kernels: Kernels<GatedResidualReadKernel = Self>>;

    fn supported(
        context: &<Self::Backend as Backend>::Context,
        model_dim: u32,
        stream_count: u32,
        low_rank_dim: u32,
    ) -> Result<bool, <Self::Backend as Backend>::Error>;

    fn new(
        context: &<Self::Backend as Backend>::Context,
        model_dim: u32,
        stream_count: u32,
        low_rank_dim: u32,
        has_injection: bool,
        has_mix_rht: bool,
        epsilon: f32,
        scale_offset: f32,
    ) -> Result<Self, <Self::Backend as Backend>::Error>;

    fn prepare_weights(
        &self,
        _down_weights: &mut <Self::Backend as Backend>::GlobalGpuBuffer,
        _up_weights: &mut <Self::Backend as Backend>::GlobalGpuBuffer,
        _context: &<Self::Backend as Backend>::Context,
    ) -> impl std::future::Future<Output = Result<(), <Self::Backend as Backend>::Error>> + Send {
        std::future::ready(Ok(()))
    }

    fn encode(
        &self,
        stream: impl BufferRef<Backend = Self::Backend>,
        weights: GatedResidualReadWeights<'_, Self::Backend>,
        mixed_output: impl BufferMut<Backend = Self::Backend>,
        injection_output: Option<impl BufferMut<Backend = Self::Backend>>,
        row_offset: u32,
        row_count: u32,
        command_buffer: &mut <<Self::Backend as Backend>::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<(), <Self::Backend as Backend>::Error>;
}
