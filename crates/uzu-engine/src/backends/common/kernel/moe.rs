use crate::backends::common::{
    Backend, CommandBuffer, Kernels,
    gpu_types::{
        activation_type::ActivationType,
        moe::{MoeExpertFormat, MoeRoutingMode, MoeWeights},
    },
};

#[derive(Debug, Clone, Copy)]
pub struct MoeExpertActivation {
    pub act_type: ActivationType,
    pub alpha: f32,
    pub gate_clipping: Option<(f32, f32)>,
    pub up_clipping: Option<(f32, f32)>,
    pub gate_soft_cap: Option<f32>,
    pub up_soft_cap: Option<f32>,
}

impl MoeExpertActivation {
    pub const SWIGLU: Self = Self {
        act_type: ActivationType::SILU,
        alpha: 1.0,
        gate_clipping: None,
        up_clipping: None,
        gate_soft_cap: None,
        up_soft_cap: None,
    };
}

pub trait MoeKernel: Sized + Send + Sync {
    type Backend: Backend<Kernels: Kernels<MoeKernel = Self>>;

    fn new(
        context: &<Self::Backend as Backend>::Context,
        model_dim: u32,
        hidden_dim: u32,
        num_shared_experts: u32,
        num_routed_total_experts: u32,
        num_routed_active_experts: u32,
        has_shared_gate: bool,
        has_router_bias: bool,
        routing_mode: MoeRoutingMode,
        weight_scale: f32,
        activation: MoeExpertActivation,
        expert_format: MoeExpertFormat,
    ) -> Result<Self, <Self::Backend as Backend>::Error>;

    fn prepare_weights(
        &self,
        _router: &mut <Self::Backend as Backend>::GlobalGpuBuffer,
        _routed_up: &mut <Self::Backend as Backend>::GlobalGpuBuffer,
        _routed_down: &mut <Self::Backend as Backend>::GlobalGpuBuffer,
        _shared_up: Option<&mut <Self::Backend as Backend>::GlobalGpuBuffer>,
        _shared_down: Option<&mut <Self::Backend as Backend>::GlobalGpuBuffer>,
        _context: &<Self::Backend as Backend>::Context,
    ) -> impl Future<Output = Result<(), <Self::Backend as Backend>::Error>> + Send {
        std::future::ready(Ok(()))
    }

    fn encode(
        &self,
        input: &<Self::Backend as Backend>::ScratchBuffer,
        weights: MoeWeights<'_, Self::Backend>,
        output: &mut <Self::Backend as Backend>::ScratchBuffer,
        batch_dim: u32,
        command_buffer: &mut <<Self::Backend as Backend>::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<(), <Self::Backend as Backend>::Error>;

    fn encode_prefill(
        &self,
        input: &<Self::Backend as Backend>::ScratchBuffer,
        weights: MoeWeights<'_, Self::Backend>,
        output: &mut <Self::Backend as Backend>::ScratchBuffer,
        batch_dim: u32,
        command_buffer: &mut <<Self::Backend as Backend>::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<(), <Self::Backend as Backend>::Error> {
        self.encode(input, weights, output, batch_dim, command_buffer)
    }
}
