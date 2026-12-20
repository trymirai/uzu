use crate::backends::common::{
    Backend, Encoder,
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

/// How a tree verification pass chooses routed experts (see [`MoeKernel::encode_tree_set`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MoeTreeSetParameters {
    /// The set grows until the rows keep this share of their acceptance-weighted mixtures, in [0, 1].
    pub mass_floor: f32,
    /// Without it the set is chosen and counted but every row keeps its own top-k.
    pub apply: bool,
}

/// The inputs of the tree expert rule for one MoE layer of a verification pass.
pub struct MoeTreeSet<'a, B: Backend> {
    /// The probability that each row of the batch (a tree node) is accepted, as f32: 1 at the root, 0 at padding rows.
    pub node_weights: &'a B::GlobalGpuBuffer,
    /// Four u32 counters the rule adds to on every pass: set size, union of the rows' own top-k, distinct experts the
    /// rows were routed to, passes.
    pub stats: &'a mut B::GlobalGpuBuffer,
    pub parameters: MoeTreeSetParameters,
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
        command_buffer: &mut Encoder<B>,
    ) -> Result<(), B::Error>;

    /// Like [`Self::encode`] for a batch of tree nodes: one set S of routed experts is chosen for the whole batch and
    /// every row routes to its top-k inside S, so the layer reads only the experts of S.
    ///
    /// The value of expert e at row n is its softmax weight relative to the row's own top-k,
    /// `v[n][e] = exp(s[n][e]) / sum_{j in top-k(n)} exp(s[n][j])`, and what row n keeps of S, `K[n]`, is the sum of
    /// its k largest values inside S (1 when S holds its own top-k). S grows greedily from empty, each step adding the
    /// expert with the largest gain `sum_n w[n] * ln(1 + max(v[n][e] - theta[n], 0) / max(K[n], 1e-3))` (`theta[n]`
    /// the k-th largest value of row n inside S, 0 while it holds fewer; ties to the smaller index): a row is worth the
    /// logarithm of what it keeps, so a share lost costs more the more the row has lost already. Once S holds an
    /// expert, it stops when `sum_n w[n] * K[n] >= mass_floor * sum_n w[n]` or when no expert adds to any weighted row
    /// any more (a floor of 1 stops only so: at the union of the weighted rows' own top-k, whatever the rounding).
    /// Every row routes to its top-k inside S, to all of S when S holds fewer; mixing weights are the softmax over the
    /// selected logits.
    ///
    /// Backends and batches without the rule route every row by itself.
    fn encode_tree_set(
        &self,
        input: &B::ScratchBuffer,
        weights: MoeWeights<'_, B>,
        output: &mut B::ScratchBuffer,
        batch_dim: u32,
        tree_set: Option<MoeTreeSet<'_, B>>,
        command_buffer: &mut Encoder<B>,
    ) -> Result<(), B::Error> {
        let _ = tree_set;
        self.encode(input, weights, output, batch_dim, command_buffer)
    }
}
