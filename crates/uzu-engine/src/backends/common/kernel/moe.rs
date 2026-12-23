use crate::backends::common::{
    Backend,
    gpu_types::{
        activation_type::ActivationType,
        moe::{MoeExpertFormat, MoeRoutingMode, MoeWeights},
    },
    kernel::matmul::TailBitingEncoding,
};

#[derive(Debug, Clone, Copy)]
pub enum MoeProjectionConfig {
    MiraiM,
    MiraiS(TailBitingEncoding),
    Nvfp4,
}

impl MoeProjectionConfig {
    pub const fn format(self) -> MoeExpertFormat {
        match self {
            Self::MiraiM => MoeExpertFormat::MiraiM,
            Self::MiraiS(_) => MoeExpertFormat::MiraiS,
            Self::Nvfp4 => MoeExpertFormat::Nvfp4,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct MoeExpertConfig {
    pub up: MoeProjectionConfig,
    pub down: MoeProjectionConfig,
}

impl MoeExpertConfig {
    pub const MIRAI_M: Self = Self {
        up: MoeProjectionConfig::MiraiM,
        down: MoeProjectionConfig::MiraiM,
    };

    pub const NVFP4: Self = Self {
        up: MoeProjectionConfig::Nvfp4,
        down: MoeProjectionConfig::Nvfp4,
    };

    pub const fn mirai_s(
        up: TailBitingEncoding,
        down: TailBitingEncoding,
    ) -> Self {
        Self {
            up: MoeProjectionConfig::MiraiS(up),
            down: MoeProjectionConfig::MiraiS(down),
        }
    }

    pub fn uniform_format(
        shared: &[Self],
        routed: &[Self],
    ) -> Option<MoeExpertFormat> {
        let mut formats = shared.iter().chain(routed).flat_map(|e| [e.up.format(), e.down.format()]);
        let first = formats.next()?;
        formats.all(|f| f == first).then_some(first)
    }
}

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
        shared_experts: &[MoeExpertConfig],
        routed_experts: &[MoeExpertConfig],
        num_routed_active_experts: u32,
        has_shared_gate: bool,
        has_router_bias: bool,
        routing_mode: MoeRoutingMode,
        weight_scale: f32,
        activation: MoeExpertActivation,
        mass_floor: Option<f32>,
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
        trie: Option<&B::GlobalGpuBuffer>,
        command_buffer: &mut B::Encoder,
    ) -> Result<(), B::Error>;
}
