use std::collections::{HashMap, hash_map::Entry};

use parking_lot::Mutex;

use crate::{
    backends::{
        common::{
            Backend, Buffer, BufferMut, CommandBuffer, CommandBufferEncoding, CommandBufferExecutable,
            CommandBufferPending, Context, CpuBuffer,
            gpu_types::{
                hadamard_order::HADAMARD_TRANSFORM_BLOCK_SIZE,
                moe::{MoeRoutingMode, MoeWeights},
            },
            kernel::moe::{MoeExpertActivation, MoeKernel},
        },
        metal::{
            Metal,
            context::MetalContext,
            error::MetalError,
            gpu_types::moe::MoeScratch,
            kernel::{MoeMetalKernel, MoePrepareExpertsMetalKernel, MoePrepareRouterMetalKernel},
        },
    },
    data_type::DataType,
};

fn routed_chunks(
    num_routed_total_experts: usize,
    pairs: usize,
) -> usize {
    // Each nonempty expert gets one chunk. Each additional chunk needs 32 more pairs.
    let nonempty = num_routed_total_experts.min(pairs);
    nonempty + (pairs - nonempty) / 32
}

fn arrival_words(
    batch_dim: usize,
    model_dim: usize,
    num_active_experts: usize,
) -> usize {
    // BatchSync occupies eight 64-byte slots after the router counters.
    let chunk_counters = if (2..=8).contains(&batch_dim) {
        batch_dim * num_active_experts
    } else {
        0
    };
    let batched = (batch_dim + 8) * 16 + chunk_counters;
    let single = (2 + num_active_experts) * 16 + model_dim / 32;
    batched.max(single)
}

pub struct MetalMoeKernel {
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
    kernels: Mutex<HashMap<u32, MoeMetalKernel>>,
}

impl MetalMoeKernel {
    /// The matrix router splits K into this many parts, so that a router of few tiles still occupies the cores.
    fn router_parts(
        &self,
        context: &MetalContext,
        batch_dim: u32,
    ) -> u32 {
        if batch_dim <= 4 {
            return 1;
        }
        let side = if context.supports_mxu {
            16
        } else {
            8
        };
        let row_tiles = self.num_routed_total_experts.div_ceil(side);
        let token_panels = if batch_dim > side {
            2
        } else {
            1
        };
        let tiles = row_tiles.div_ceil(4) * batch_dim.div_ceil(side * token_panels);
        let blocks = self.model_dim.div_ceil(4 * side);
        let max_parts = (context.gpu_core_count / tiles).clamp(1, blocks);
        let blocks_per_part = blocks.div_ceil(max_parts);
        blocks.div_ceil(blocks_per_part)
    }
}

impl MoeKernel for MetalMoeKernel {
    type Backend = Metal;

    fn new(
        _context: &MetalContext,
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
    ) -> Result<Self, MetalError> {
        assert!(model_dim > 256);
        assert!(u64::from(num_shared_experts) + u64::from(num_routed_total_experts) > 1);
        assert!(model_dim.is_multiple_of(HADAMARD_TRANSFORM_BLOCK_SIZE));
        assert!(hidden_dim.is_multiple_of(HADAMARD_TRANSFORM_BLOCK_SIZE));
        assert!(u64::from(num_shared_experts) + u64::from(num_routed_active_experts) <= 256);
        assert!(!has_shared_gate || num_shared_experts > 0);
        Ok(Self {
            model_dim,
            hidden_dim,
            num_shared_experts,
            num_routed_total_experts,
            num_routed_active_experts,
            has_shared_gate,
            has_router_bias,
            routing_mode,
            weight_scale,
            activation,
            kernels: Mutex::new(HashMap::new()),
        })
    }

    async fn prepare_weights(
        &self,
        router: &mut <Metal as Backend>::GlobalGpuBuffer,
        routed_up: &mut <Metal as Backend>::GlobalGpuBuffer,
        routed_down: &mut <Metal as Backend>::GlobalGpuBuffer,
        shared_up: Option<&mut <Metal as Backend>::GlobalGpuBuffer>,
        shared_down: Option<&mut <Metal as Backend>::GlobalGpuBuffer>,
        context: &MetalContext,
    ) -> Result<(), MetalError> {
        let mut cb = context.create_command_buffer(Some("prepare MoE weights"), None)?;
        let mut packed_router = context.create_buffer_gpu(router.size())?;
        MoePrepareRouterMetalKernel::new(context)?.encode(
            &*router,
            &mut packed_router,
            self.model_dim,
            self.num_routed_total_experts,
            &mut cb,
        );
        let (packed_routed, packed_shared) = if context.supports_mxu {
            let prepare = MoePrepareExpertsMetalKernel::new(context)?;
            let mut packed_routed_up = context.create_buffer_gpu(routed_up.size())?;
            let mut packed_routed_down = context.create_buffer_gpu(routed_down.size())?;
            prepare.encode(
                &*routed_up,
                &mut packed_routed_up,
                self.model_dim,
                2 * self.hidden_dim,
                self.num_routed_total_experts,
                &mut cb,
            );
            prepare.encode(
                &*routed_down,
                &mut packed_routed_down,
                self.hidden_dim,
                self.model_dim,
                self.num_routed_total_experts,
                &mut cb,
            );
            let packed_shared = match (shared_up.as_deref(), shared_down.as_deref()) {
                (Some(su), Some(sd)) => {
                    let mut packed_shared_up = context.create_buffer_gpu(su.size())?;
                    let mut packed_shared_down = context.create_buffer_gpu(sd.size())?;
                    prepare.encode(
                        su,
                        &mut packed_shared_up,
                        self.model_dim,
                        2 * self.hidden_dim,
                        self.num_shared_experts,
                        &mut cb,
                    );
                    prepare.encode(
                        sd,
                        &mut packed_shared_down,
                        self.hidden_dim,
                        self.model_dim,
                        self.num_shared_experts,
                        &mut cb,
                    );
                    Some((packed_shared_up, packed_shared_down))
                },
                (None, None) => None,
                _ => unreachable!(),
            };
            (Some((packed_routed_up, packed_routed_down)), packed_shared)
        } else {
            (None, None)
        };

        cb.end_encoding().submit().wait_until_completed().await?;
        *router = packed_router;
        if let Some((packed_routed_up, packed_routed_down)) = packed_routed {
            *routed_up = packed_routed_up;
            *routed_down = packed_routed_down;
        }
        if let (Some((packed_shared_up, packed_shared_down)), Some(su), Some(sd)) =
            (packed_shared, shared_up, shared_down)
        {
            *su = packed_shared_up;
            *sd = packed_shared_down;
        }
        Ok(())
    }

    fn encode(
        &self,
        input: &<Metal as Backend>::ScratchBuffer,
        weights: MoeWeights<'_, Metal>,
        output: &mut <Metal as Backend>::ScratchBuffer,
        batch_dim: u32,
        command_buffer: &mut <<Metal as Backend>::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<(), MetalError> {
        assert!(batch_dim <= 1024);

        let routed = self.num_routed_total_experts as usize;
        let pairs = batch_dim as usize * self.num_routed_active_experts as usize;
        // In sparse scalar batches, computing the few repeated experts costs less than grouping every pair.
        let group_routes = batch_dim > 4 || (batch_dim > 1 && pairs > routed / 8);
        let router_parts = self.router_parts(command_buffer.context(), batch_dim);
        let activation = self.activation;
        let (gate_min, gate_max) = activation.gate_clipping.unwrap_or((f32::NEG_INFINITY, f32::INFINITY));
        let (up_min, up_max) = activation.up_clipping.unwrap_or((f32::NEG_INFINITY, f32::INFINITY));
        let mut kernels = self.kernels.lock();
        let kernel = match kernels.entry(batch_dim) {
            Entry::Occupied(entry) => entry.into_mut(),
            Entry::Vacant(entry) => entry.insert(MoeMetalKernel::new(
                command_buffer.context(),
                batch_dim,
                self.model_dim,
                self.hidden_dim,
                self.num_shared_experts,
                self.num_routed_total_experts,
                self.num_routed_active_experts,
                self.has_shared_gate,
                weights.gate_input_signs.is_some(),
                self.has_router_bias,
                self.routing_mode,
                self.weight_scale,
                activation.act_type,
                activation.alpha,
                gate_min,
                gate_max,
                up_min,
                up_max,
                activation.gate_soft_cap.is_some(),
                activation.gate_soft_cap.unwrap_or_default(),
                activation.up_soft_cap.is_some(),
                activation.up_soft_cap.unwrap_or_default(),
                group_routes,
                router_parts,
            )?),
        };

        let num_active_experts = self.num_shared_experts + self.num_routed_active_experts;

        // The kernel counts and waits from its first instruction, so what it counts in is zeroed here: the expert
        // counts, the logits that the parts of a split router add up, and the arrival counters.
        let logit_words = batch_dim as usize * routed;
        let count_words = (routed + 1).next_multiple_of(16);
        let split_logit_words = if router_parts > 1 {
            logit_words.next_multiple_of(16)
        } else {
            0
        };
        let arrival_words = arrival_words(batch_dim as usize, self.model_dim as usize, num_active_experts as usize);
        let mut counters =
            command_buffer.allocate_constant((count_words + split_logit_words + arrival_words) * size_of::<u32>())?;
        counters.as_slice_mut::<u32>().fill(0);

        let (routed_work_words, pair_shape) = if !group_routes {
            (None, None)
        } else if batch_dim <= 8 {
            (Some(routed.min(pairs)), Some([self.num_routed_total_experts, batch_dim]))
        } else {
            (Some(routed + 1 + 3 * routed_chunks(routed, pairs)), Some([batch_dim, self.num_routed_active_experts]))
        };
        let mut routed_work =
            routed_work_words.map(|words| command_buffer.allocate_scratch(words * size_of::<u32>())).transpose()?;
        let mut logits =
            (router_parts == 1).then(|| command_buffer.allocate_scratch(logit_words * size_of::<f32>())).transpose()?;
        // A single token keeps one row per active expert, a batch one accumulator row per token.
        let down_rows = if batch_dim == 1 {
            num_active_experts
        } else {
            batch_dim
        };
        let mut down_accum = command_buffer.allocate_scratch_for_shape(&[down_rows, self.model_dim], DataType::F32)?;
        let mut grouped_pairs =
            pair_shape.map(|shape| command_buffer.allocate_scratch_for_shape(&shape, DataType::U32)).transpose()?;
        let mut expert_ids =
            command_buffer.allocate_scratch_for_shape(&[batch_dim, num_active_experts], DataType::U32)?;
        let mut expert_scores =
            command_buffer.allocate_scratch_for_shape(&[batch_dim, num_active_experts], DataType::F32)?;
        let mut hidden_output = command_buffer
            .allocate_scratch_for_shape(&[batch_dim, num_active_experts, self.hidden_dim], DataType::BF16)?;

        let scratch = MoeScratch {
            logits: logits.as_mut(),
            down_accum: &mut down_accum,
            routed_work: routed_work.as_mut(),
            grouped_pairs: grouped_pairs.as_mut(),
            expert_ids: &mut expert_ids,
            expert_scores: &mut expert_scores,
            hidden_output: &mut hidden_output,
        };

        kernel.encode(input, weights, scratch, &mut counters, output, command_buffer);

        Ok(())
    }
}
