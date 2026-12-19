use std::collections::{HashMap, hash_map::Entry};

use parking_lot::Mutex;

use crate::{
    backends::{
        common::{
            Buffer, BufferMut, CommandBufferEncoding, CommandBufferExecutable, CommandBufferPending, Context,
            CpuBuffer,
            gpu_types::moe::{MoeExpertFormat, MoeWeights},
            kernel::moe::MoeTreeSet,
        },
        metal::{
            Metal,
            command_buffer::MetalCommandBufferEncoding,
            context::MetalContext,
            error::MetalError,
            gpu_types::moe::{MoeMatmul, MoeScratch},
            kernel::{
                MoeMegaMetalKernel, MoePrepareExpertsMetalKernel, MoePrepareRouterMetalKernel,
                moe::{GlobalGpuBuffer, MoeIntermediates, MoeShape, ScratchBuffer},
            },
        },
    },
    data_type::DataType,
};

#[derive(Default)]
pub(super) struct MoeMega {
    /// Keyed by batch size, the mode of the tree rule (0 off, 1 applied, 2 counted only) and its form (logarithmic gains,
    /// mass floor).
    kernels: Mutex<HashMap<(u32, u32, (bool, bool)), MoeMegaMetalKernel>>,
}

fn arrival_words(
    batch_dim: usize,
    model_dim: usize,
    hidden_dim: usize,
    num_active_experts: usize,
    mirai_s: bool,
) -> usize {
    // BatchSync occupies six 64-byte slots after the router counters.
    let h128_counters = if mirai_s {
        batch_dim * num_active_experts * (hidden_dim / 128)
    } else {
        0
    };
    let chunk_counters = if (2..=8).contains(&batch_dim) || mirai_s {
        batch_dim * num_active_experts
    } else {
        0
    };
    let router_lines = if batch_dim <= 8 || mirai_s {
        batch_dim
    } else {
        batch_dim.div_ceil(16)
    };
    let batched = (router_lines + 6) * 16 + chunk_counters + h128_counters;
    let single = (4 + num_active_experts) * 16 + model_dim / 32 + h128_counters;
    batched.max(single)
}

impl MoeShape {
    fn expert_matmul(
        &self,
        context: &MetalContext,
        batch_dim: u32,
    ) -> MoeMatmul {
        let matrix = if context.supports_mxu_narrow_tile_sizes {
            MoeMatmul::Mxu8x16x16
        } else if context.supports_mxu {
            MoeMatmul::Mxu16x16x16
        } else {
            MoeMatmul::SimdMat8x8x8
        };
        if batch_dim > 4 || (context.supports_mxu && (batch_dim > 2 || self.expert_format == MoeExpertFormat::MiraiS)) {
            matrix
        } else {
            MoeMatmul::Simd
        }
    }

    /// The matrix router splits K into this many parts, so that a router of few tiles still occupies the cores.
    fn router_parts(
        &self,
        context: &MetalContext,
        batch_dim: u32,
        matmul: MoeMatmul,
    ) -> u32 {
        if batch_dim == 1 || (batch_dim <= 4 && matmul != MoeMatmul::Mxu8x16x16) {
            return 1;
        }
        let side = if matmul.is_mxu() {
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

impl MoeMega {
    pub(super) async fn prepare_weights(
        shape: &MoeShape,
        router: &mut GlobalGpuBuffer,
        routed_up: &mut GlobalGpuBuffer,
        routed_down: &mut GlobalGpuBuffer,
        shared_up: Option<&mut GlobalGpuBuffer>,
        shared_down: Option<&mut GlobalGpuBuffer>,
        context: &MetalContext,
    ) -> Result<(), MetalError> {
        let mut cb = context.create_command_buffer(Some("prepare MoE weights"), None)?;
        let mut packed_router = context.create_buffer_gpu(router.size())?;
        MoePrepareRouterMetalKernel::new(context)?.encode(
            &*router,
            &mut packed_router,
            shape.model_dim,
            shape.num_routed_total_experts,
            &mut cb,
        );
        let (packed_routed, packed_shared) = if context.supports_mxu && shape.expert_format != MoeExpertFormat::MiraiS {
            let prepare = MoePrepareExpertsMetalKernel::new(context, shape.expert_format == MoeExpertFormat::MiraiM)?;
            let mut packed_routed_up = context.create_buffer_gpu(routed_up.size())?;
            let mut packed_routed_down = context.create_buffer_gpu(routed_down.size())?;
            prepare.encode(
                &*routed_up,
                &mut packed_routed_up,
                shape.model_dim,
                2 * shape.hidden_dim,
                shape.num_routed_total_experts,
                &mut cb,
            );
            prepare.encode(
                &*routed_down,
                &mut packed_routed_down,
                shape.hidden_dim,
                shape.model_dim,
                shape.num_routed_total_experts,
                &mut cb,
            );
            let packed_shared = match (shared_up.as_deref(), shared_down.as_deref()) {
                (Some(su), Some(sd)) => {
                    let mut packed_shared_up = context.create_buffer_gpu(su.size())?;
                    let mut packed_shared_down = context.create_buffer_gpu(sd.size())?;
                    prepare.encode(
                        su,
                        &mut packed_shared_up,
                        shape.model_dim,
                        2 * shape.hidden_dim,
                        shape.num_shared_experts,
                        &mut cb,
                    );
                    prepare.encode(
                        sd,
                        &mut packed_shared_down,
                        shape.hidden_dim,
                        shape.model_dim,
                        shape.num_shared_experts,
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

    pub(super) fn encode(
        &self,
        shape: &MoeShape,
        input: &ScratchBuffer,
        weights: MoeWeights<'_, Metal>,
        tail_biting: Option<&(GlobalGpuBuffer, GlobalGpuBuffer)>,
        output: &mut ScratchBuffer,
        batch_dim: u32,
        mut intermediates: MoeIntermediates<impl BufferMut<Metal>>,
        tree_set: Option<MoeTreeSet<'_, Metal>>,
        command_buffer: &mut MetalCommandBufferEncoding,
    ) -> Result<(), MetalError> {
        let num_active_experts = shape.num_active_experts();
        let tree_set_mode = match &tree_set {
            None => 0,
            Some(tree_set) if tree_set.parameters.apply => 1,
            Some(_) => 2,
        };
        // The rule's form is compiled into the kernel: (logarithmic gains, mass floor).
        let tree_set_form = tree_set
            .as_ref()
            .map_or((false, false), |tree_set| (tree_set.parameters.log_gain, tree_set.parameters.mass_floor > 0.0));
        let routed = shape.num_routed_total_experts as usize;
        let pairs = batch_dim as usize * shape.num_routed_active_experts as usize;
        let (matmul, router_parts) = {
            let context = command_buffer.context();
            let matmul = shape.expert_matmul(context, batch_dim);
            let router_parts = shape.router_parts(context, batch_dim, matmul);
            (matmul, router_parts)
        };
        // Even a sparse verifier batch can select the same expert for several rows.
        let mxu = matches!(matmul, MoeMatmul::Mxu16x16x16 | MoeMatmul::Mxu8x16x16);
        let group_routes = batch_dim > 4 || (batch_dim > 1 && (mxu || pairs > routed / 8));

        // The kernel counts and waits from its first instruction, so what it counts in is zeroed here: the expert
        // counts, the logits that the parts of a split router add up, and the arrival counters.
        let logit_words = batch_dim as usize * routed;
        let count_words = (routed + 1).next_multiple_of(16);
        let split_logit_words = if router_parts > 1 {
            logit_words.next_multiple_of(16)
        } else {
            0
        };
        let mirai_s = shape.expert_format == MoeExpertFormat::MiraiS;
        let arrival_words = arrival_words(
            batch_dim as usize,
            shape.model_dim as usize,
            shape.hidden_dim as usize,
            num_active_experts as usize,
            mirai_s,
        );
        let mut counters =
            command_buffer.allocate_constant((count_words + split_logit_words + arrival_words) * size_of::<u32>())?;
        counters.as_slice_mut::<u32>().fill(0);

        let mut routed_work =
            group_routes.then(|| command_buffer.allocate_scratch(routed.min(pairs) * size_of::<u32>())).transpose()?;
        let mut logits =
            (router_parts == 1).then(|| command_buffer.allocate_scratch(logit_words * size_of::<f32>())).transpose()?;
        // A single token keeps one row per active expert, a batch one accumulator row per token.
        let down_rows = if batch_dim == 1 {
            num_active_experts
        } else {
            batch_dim
        };
        let mut down_accum = command_buffer.allocate_scratch_for_shape(&[down_rows, shape.model_dim], DataType::F32)?;
        let mut grouped_pairs = group_routes
            .then(|| {
                command_buffer.allocate_scratch_for_shape(&[shape.num_routed_total_experts, batch_dim], DataType::U32)
            })
            .transpose()?;
        let mut rotated_input = mirai_s
            .then(|| {
                let dtype = if mxu {
                    DataType::I8
                } else {
                    DataType::BF16
                };
                command_buffer.allocate_scratch_for_shape(&[batch_dim, shape.model_dim], dtype)
            })
            .transpose()?;
        let mut input_scales = (mirai_s && mxu)
            .then(|| {
                command_buffer.allocate_scratch_for_shape(&[batch_dim, (shape.model_dim / 128) * 2], DataType::F32)
            })
            .transpose()?;
        let mut hidden_scales = (mirai_s && mxu)
            .then(|| {
                command_buffer.allocate_scratch_for_shape(
                    &[batch_dim, num_active_experts, (shape.hidden_dim / 128) * 2],
                    DataType::F32,
                )
            })
            .transpose()?;
        let mut up_gate_tmp = mirai_s
            .then(|| {
                command_buffer
                    .allocate_scratch_for_shape(&[batch_dim, num_active_experts, 2 * shape.hidden_dim], DataType::BF16)
            })
            .transpose()?;

        let activation = shape.activation;
        let (gate_min, gate_max) = activation.gate_clipping.unwrap_or((f32::NEG_INFINITY, f32::INFINITY));
        let (up_min, up_max) = activation.up_clipping.unwrap_or((f32::NEG_INFINITY, f32::INFINITY));
        let mut kernels = self.kernels.lock();
        let kernel = match kernels.entry((batch_dim, tree_set_mode, tree_set_form)) {
            Entry::Occupied(entry) => entry.into_mut(),
            Entry::Vacant(entry) => entry.insert(MoeMegaMetalKernel::new(
                command_buffer.context(),
                matmul,
                batch_dim,
                shape.model_dim,
                shape.hidden_dim,
                shape.num_shared_experts,
                shape.num_routed_total_experts,
                shape.num_routed_active_experts,
                shape.has_shared_gate,
                shape.has_router_bias,
                shape.expert_format,
                shape.routing_mode,
                shape.weight_scale,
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
                tree_set_mode,
                tree_set_form.0,
                tree_set_form.1,
            )?),
        };
        let scratch = MoeScratch {
            logits: logits.as_mut(),
            down_accum: &mut down_accum,
            routed_work: routed_work.as_mut(),
            grouped_pairs: grouped_pairs.as_mut(),
            expert_ids: intermediates.expert_ids,
            expert_scores: &mut intermediates.expert_scores,
            hidden_output: &mut intermediates.hidden_output,
            rotated_input: rotated_input.as_mut(),
            input_scales: input_scales.as_mut(),
            hidden_scales: hidden_scales.as_mut(),
            up_gate_tmp: up_gate_tmp.as_mut(),
        };

        // The rule announces experts here (see `TreeSet` in the kernel): the slots taken, then 128 slots marked unwritten.
        let mut tree_set_scratch = tree_set
            .as_ref()
            .map(|_| -> Result<_, MetalError> {
                let mut scratch = command_buffer.allocate_constant((32 + 128) * size_of::<u32>())?;
                let words = scratch.as_slice_mut::<u32>();
                words[..32].fill(0);
                words[32..].fill(u32::MAX);
                Ok(scratch)
            })
            .transpose()?;
        let (node_weights, stats, parameters) = match tree_set {
            Some(MoeTreeSet {
                node_weights,
                stats,
                parameters,
            }) => {
                assert!(node_weights.size() >= batch_dim as usize * size_of::<f32>());
                assert!(stats.size() >= 4 * size_of::<u32>());
                assert!((0.0..=1.0).contains(&parameters.mass_floor), "mass_floor {}", parameters.mass_floor);
                (Some(node_weights), Some(stats), Some(parameters))
            },
            None => (None, None, None),
        };
        kernel.encode(
            input,
            weights,
            tail_biting.map(|(up, _)| up),
            tail_biting.map(|(_, down)| down),
            scratch,
            &mut counters,
            output,
            node_weights,
            stats,
            tree_set_scratch.as_mut(),
            parameters.map(|parameters| parameters.threshold),
            parameters.map(|parameters| parameters.mass_floor),
            parameters.map(|parameters| parameters.min_size.unwrap_or(shape.num_routed_active_experts)),
            parameters.map(|parameters| parameters.max_set),
            command_buffer,
        );

        Ok(())
    }
}
