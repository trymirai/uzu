use crate::backends::common::{
    Backend, CommandBuffer,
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

pub trait MoeKernel<B: Backend>: Sized + Send + Sync {
    fn new(
        context: &B::Context,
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
    ) -> Result<Self, B::Error>;

    fn prepare_weights(
        &self,
        _router: &mut B::GlobalGpuBuffer,
        _routed_up: &mut B::GlobalGpuBuffer,
        _routed_down: &mut B::GlobalGpuBuffer,
        _shared_up: Option<&mut B::GlobalGpuBuffer>,
        _shared_down: Option<&mut B::GlobalGpuBuffer>,
        _context: &B::Context,
    ) -> impl Future<Output = Result<(), B::Error>> + Send {
        std::future::ready(Ok(()))
    }

    fn encode(
        &self,
        input: &B::ScratchBuffer,
        weights: MoeWeights<'_, B>,
        output: &mut B::ScratchBuffer,
        batch_dim: u32,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer<B>>::Encoding,
    ) -> Result<(), B::Error>;
}
