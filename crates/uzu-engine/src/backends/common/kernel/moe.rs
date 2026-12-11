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

/// How a tree verification pass chooses routed experts (see [`MoeKernel::encode_tree_set`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MoeTreeSetParameters {
    /// The set stops growing once the best gain is below this.
    pub threshold: f32,
    /// The set never holds more experts than this (at least the number of active experts).
    pub max_set: u32,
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

    /// Like [`Self::encode`] for a batch of tree nodes: one set S of routed experts is chosen for the whole batch and
    /// every row routes to its top-k inside S, so the layer reads only the experts of S.
    ///
    /// The value of expert e at row n is its softmax weight relative to the row's own top-k,
    /// `v[n][e] = exp(s[n][e]) / sum_{j in top-k(n)} exp(s[n][j])`. S grows greedily from empty, each step adding
    /// the expert with the largest gain `sum_n w[n] * max(v[n][e] - theta[n], 0)` (`theta[n]` the k-th largest value
    /// of row n inside S, 0 while |S| < k; ties to the smaller index). The first k experts are always taken, then S
    /// grows while the best gain is at least `threshold` and |S| < `max_set`. Mixing weights are the softmax over the
    /// selected logits.
    ///
    /// Backends and batches without the rule route every row by itself.
    fn encode_tree_set(
        &self,
        input: &<Self::Backend as Backend>::ScratchBuffer,
        weights: MoeWeights<'_, Self::Backend>,
        output: &mut <Self::Backend as Backend>::ScratchBuffer,
        batch_dim: u32,
        tree_set: Option<MoeTreeSet<'_, Self::Backend>>,
        command_buffer: &mut <<Self::Backend as Backend>::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<(), <Self::Backend as Backend>::Error> {
        let _ = tree_set;
        self.encode(input, weights, output, batch_dim, command_buffer)
    }
}
