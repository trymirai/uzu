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

/// How a tree verification pass chooses routed experts (see [`MoeKernel::encode_tree_set`]). The set grows while any of
/// the three reasons to grow holds -- it is smaller than `min_size`, the best gain is at least `threshold`, the rows keep
/// less than `mass_floor` of their mixtures -- and never past `max_set` experts.
///
/// Two rules are this one with different parameters: [`Self::thresholds`] (a gain threshold, at least the experts a row
/// selects, linear gains) and [`Self::mass_floor`] (no threshold, a mass floor, logarithmic gains).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MoeTreeSetParameters {
    /// The set grows while the best gain is at least this (`f32::INFINITY`: never for the gain alone).
    pub threshold: f32,
    /// The set grows while it holds fewer experts than this; `None` is the number of experts a row selects (k).
    pub min_size: Option<u32>,
    /// The set grows while the rows keep less than this share of their acceptance-weighted mixtures, in [0, 1].
    pub mass_floor: f32,
    /// The set never holds more experts than this.
    pub max_set: u32,
    /// Gains of a row are `ln(1 + rise / max(kept, 1e-3))` instead of the rise of what it keeps.
    pub log_gain: bool,
    /// Without it the set is chosen and counted but every row keeps its own top-k.
    pub apply: bool,
}

impl MoeTreeSetParameters {
    /// The threshold rule: at least the k experts a row selects, then grow while the best linear gain reaches
    /// `threshold`, at most `max_set` experts.
    pub fn thresholds(
        threshold: f32,
        max_set: u32,
        apply: bool,
    ) -> Self {
        Self {
            threshold,
            min_size: None,
            mass_floor: 0.0,
            max_set,
            log_gain: false,
            apply,
        }
    }

    /// The mass-floor rule: no threshold, at least one expert, grow with logarithmic gains until the rows keep
    /// `mass_floor` of their acceptance-weighted mixtures.
    pub fn mass_floor(
        mass_floor: f32,
        apply: bool,
    ) -> Self {
        Self {
            threshold: f32::INFINITY,
            min_size: Some(1),
            mass_floor,
            max_set: u32::MAX,
            log_gain: true,
            apply,
        }
    }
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
    /// expert with the largest gain `sum_n w[n] * g(max(v[n][e] - theta[n], 0), K[n])` (`theta[n]` the k-th largest
    /// value of row n inside S, 0 while it holds fewer; ties to the smaller index), where `g(x, K) = x`, or with
    /// `log_gain` `ln(1 + x / max(K, 1e-3))`: a row worth the logarithm of what it keeps, so a share lost
    /// costs more the more the row has lost already. Before each addition S stops if it holds `max_set` experts, or if
    /// it holds `min_size`, the best gain is below `threshold` and `sum_n w[n] * K[n] >= mass_floor * sum_n w[n]` (the
    /// floor capped at what the rows keep with all their own experts, so a floor of 1 ends at the union of the
    /// weighted rows' own top-k whatever the rounding). Every row routes to its top-k inside S, to all of S when S
    /// holds fewer; mixing weights are the softmax over the selected logits.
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
