use crate::{
    backends::{
        common::{
            BufferMut, BufferRef, CommandBufferEncoding, CpuBuffer,
            gpu_types::moe::{MoeExpertFormat, MoeWeights},
        },
        metal::{
            Metal,
            command_buffer::MetalCommandBufferEncoding,
            context::MetalContext,
            error::MetalError,
            gpu_types::matmul::MetalMatmul,
            kernel::{
                MoeDownMetalKernel, MoeGateUpMetalKernel, MoeGroupExpertsMetalKernel, MoeOutputMetalKernel,
                MoePrepareInputMetalKernel, MoeRouterLogitsMetalKernel, MoeSelectExpertsMetalKernel,
                MoeSelectTreeSetMetalKernel,
                moe::{GlobalGpuBuffer, MoeIntermediates, MoeShape, ScratchBuffer},
            },
        },
    },
    data_type::DataType,
};

struct Projections {
    gate_up: MoeGateUpMetalKernel,
    down: MoeDownMetalKernel,
}

impl Projections {
    fn encode(
        &self,
        input: &ScratchBuffer,
        input_scales: Option<&ScratchBuffer>,
        weights: MoeWeights<'_, Metal>,
        tail_biting: Option<&(GlobalGpuBuffer, GlobalGpuBuffer)>,
        routes: impl BufferRef<Metal>,
        chunks: Option<&ScratchBuffer>,
        mut sync: impl BufferMut<Metal>,
        hidden_output: &mut ScratchBuffer,
        mut hidden_scales: Option<&mut ScratchBuffer>,
        expert_scores: &ScratchBuffer,
        accum: &mut ScratchBuffer,
        batch: u32,
        cb: &mut MetalCommandBufferEncoding,
    ) {
        self.gate_up.encode(
            input,
            weights,
            tail_biting.map(|(up, _)| up),
            routes,
            chunks,
            sync.reborrow(),
            input_scales,
            &mut *hidden_output,
            hidden_scales.as_deref_mut(),
            batch,
            cb,
        );
        self.down.encode(
            &*hidden_output,
            weights,
            tail_biting.map(|(_, down)| down),
            routes,
            chunks,
            sync.reborrow(),
            expert_scores,
            hidden_scales.as_deref(),
            accum,
            batch,
            cb,
        );
    }
}

pub(super) struct MoeStaged {
    chunk_size: u32,
    int8_mxu: bool,
    logits: MoeRouterLogitsMetalKernel,
    select_direct: Option<MoeSelectExpertsMetalKernel>,
    select_grouped: MoeSelectExpertsMetalKernel,
    select_tree_set: Option<MoeSelectTreeSetMetalKernel>,
    group: MoeGroupExpertsMetalKernel,
    prepare_in_grouped: Option<MoePrepareInputMetalKernel>,
    prepare_in_direct: Option<MoePrepareInputMetalKernel>,
    direct: Option<Projections>,
    grouped: Projections,
    finish: MoeOutputMetalKernel,
}

impl MoeStaged {
    pub(super) fn new(
        context: &MetalContext,
        shape: &MoeShape,
        needs_direct: bool,
    ) -> Result<Self, MetalError> {
        let model = shape.model_dim;
        let hidden = shape.hidden_dim;
        let shared = shape.num_shared_experts;
        let routed = shape.num_routed_total_experts;
        let top_k = shape.num_routed_active_experts;
        let active = shape.num_active_experts();
        let format = shape.expert_format;
        let activation = shape.activation;
        let (gate_min, gate_max) = activation.gate_clipping.unwrap_or((f32::NEG_INFINITY, f32::INFINITY));
        let (up_min, up_max) = activation.up_clipping.unwrap_or((f32::NEG_INFINITY, f32::INFINITY));
        let matmul = MetalMatmul::best_for(context);
        let int8_mxu = matmul.is_mxu()
            && match format {
                MoeExpertFormat::MiraiM => model.is_multiple_of(64) && hidden.is_multiple_of(64),
                MoeExpertFormat::MiraiS => true,
                MoeExpertFormat::Nvfp4 => false,
            };
        let chunk_size = if matmul.is_mxu() {
            32
        } else {
            16
        };
        let projections = |grouped| -> Result<Projections, MetalError> {
            Ok(Projections {
                gate_up: MoeGateUpMetalKernel::new(
                    context,
                    matmul,
                    model,
                    hidden,
                    shared,
                    active,
                    format,
                    int8_mxu,
                    grouped,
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
                )?,
                down: MoeDownMetalKernel::new(
                    context, matmul, model, hidden, shared, active, format, int8_mxu, grouped,
                )?,
            })
        };
        let needs_prepare = format == MoeExpertFormat::MiraiS || int8_mxu;
        let prepare_in_grouped = needs_prepare
            .then(|| MoePrepareInputMetalKernel::new(context, model, format, int8_mxu, true))
            .transpose()?;
        let prepare_in_direct = (needs_prepare && needs_direct)
            .then(|| MoePrepareInputMetalKernel::new(context, model, format, int8_mxu, false))
            .transpose()?;
        let select = |record_routes| {
            MoeSelectExpertsMetalKernel::new(
                context,
                model,
                shared,
                routed,
                top_k,
                shape.has_shared_gate,
                shape.routing_mode,
                shape.weight_scale,
                record_routes,
            )
        };
        Ok(Self {
            chunk_size,
            int8_mxu,
            logits: MoeRouterLogitsMetalKernel::new(context, matmul, model, routed, shape.has_router_bias)?,
            select_direct: needs_direct.then(|| select(false)).transpose()?,
            select_grouped: select(true)?,
            select_tree_set: shape
                .mass_floor
                .map(|mass_floor| {
                    MoeSelectTreeSetMetalKernel::new(
                        context,
                        model,
                        shared,
                        routed,
                        shape.num_routed_active_experts,
                        shape.has_shared_gate,
                        shape.weight_scale,
                        mass_floor,
                    )
                })
                .transpose()?,
            group: MoeGroupExpertsMetalKernel::new(context, shared, routed, chunk_size)?,
            prepare_in_grouped,
            prepare_in_direct,
            direct: needs_direct.then(|| projections(false)).transpose()?,
            grouped: projections(true)?,
            finish: MoeOutputMetalKernel::new(context, model, format)?,
        })
    }

    pub(super) fn encode(
        &self,
        shape: &MoeShape,
        input: &ScratchBuffer,
        weights: MoeWeights<'_, Metal>,
        tail_biting: Option<&(GlobalGpuBuffer, GlobalGpuBuffer)>,
        output: &mut ScratchBuffer,
        batch: u32,
        trie: Option<&GlobalGpuBuffer>,
        mut intermediates: MoeIntermediates<impl BufferMut<Metal>>,
        cb: &mut MetalCommandBufferEncoding,
    ) -> Result<(), MetalError> {
        let routed = shape.num_routed_total_experts;
        let active = shape.num_active_experts();
        let use_tree_set = shape.mass_floor.is_some() && trie.is_some();
        let grouped = use_tree_set
            || self.direct.is_none()
            || (batch > 1 && batch * active >= 2 * (routed + shape.num_shared_experts));
        let rows_per_token = if grouped {
            1
        } else {
            active
        };

        let mut logits = cb.allocate_scratch_for_shape(&[batch, routed], DataType::F32)?;
        self.logits.encode(input, weights.router_weights, weights.router_bias, &mut logits, batch, cb);

        // StagedSync (three 64-byte cache lines: chunk_count, gate_up_queue, down_queue) + per-expert counts.
        let sync_words = 3 * 16
            + if grouped {
                routed as usize
            } else {
                0
            };
        let mut sync = cb.allocate_constant(sync_words * size_of::<u32>())?;
        sync.as_slice_mut::<u32>().fill(0);

        let mut routes = grouped.then(|| cb.allocate_scratch_for_shape(&[routed, batch], DataType::U32)).transpose()?;
        if use_tree_set {
            let scratch_floats = batch as usize * (routed + shape.num_routed_active_experts + 3) as usize;
            let mut tree_scratch = cb.allocate_scratch(scratch_floats * size_of::<f32>())?;
            self.select_tree_set.as_ref().unwrap().encode(
                input,
                weights,
                &logits,
                trie.unwrap(),
                &mut tree_scratch,
                intermediates.expert_ids.reborrow(),
                &mut intermediates.expert_scores,
                routes.as_mut().unwrap(),
                &mut sync,
                batch,
                cb,
            );
        } else if grouped {
            self.select_grouped.encode(
                input,
                weights,
                &mut logits,
                intermediates.expert_ids.reborrow(),
                &mut intermediates.expert_scores,
                routes.as_mut(),
                Some(&mut sync),
                batch,
                cb,
            );
        } else {
            self.select_direct.as_ref().unwrap().encode(
                input,
                weights,
                &mut logits,
                intermediates.expert_ids.reborrow(),
                &mut intermediates.expert_scores,
                None::<&mut ScratchBuffer>,
                None::<&mut ScratchBuffer>,
                batch,
                cb,
            );
        }

        let mut accum = cb.allocate_scratch_for_shape(&[batch, rows_per_token, shape.model_dim], DataType::F32)?;

        let (mut prepared, mut input_scales, mut hidden_scales);
        let prepare_in = if grouped {
            self.prepare_in_grouped.as_ref()
        } else {
            self.prepare_in_direct.as_ref()
        };
        let (input, input_scales, hidden_scales, accum_zeroed) = if let Some(prepare) = prepare_in {
            let group_size = if shape.expert_format == MoeExpertFormat::MiraiS {
                128
            } else {
                64
            };
            let (in_dtype, scales_pair) = if self.int8_mxu {
                input_scales =
                    cb.allocate_scratch_for_shape(&[batch, (shape.model_dim / group_size) * 2], DataType::F32)?;
                hidden_scales = cb
                    .allocate_scratch_for_shape(&[batch, active, (shape.hidden_dim / group_size) * 2], DataType::F32)?;
                (DataType::I8, Some((&mut input_scales, &mut hidden_scales)))
            } else {
                (DataType::BF16, None)
            };
            prepared = cb.allocate_scratch_for_shape(&[batch, shape.model_dim], in_dtype)?;
            let (mut in_sc, hid_sc) = match scales_pair {
                Some((i, h)) => (Some(i), Some(h)),
                None => (None, None),
            };
            prepare.encode(
                input,
                weights.up_input_signs,
                &mut prepared,
                in_sc.as_deref_mut(),
                grouped.then_some(&mut accum),
                batch,
                cb,
            );
            (&prepared, in_sc.map(|s| &*s), hid_sc, grouped)
        } else {
            (input, None, None, false)
        };

        if grouped {
            let pairs = batch as usize * shape.num_routed_active_experts as usize;
            let nonempty = (routed as usize).min(pairs);
            let max_chunks = nonempty + (pairs - nonempty) / self.chunk_size as usize;
            let mut chunks = cb.allocate_scratch(max_chunks.max(1) * 3 * size_of::<u32>())?;
            self.group.encode(&mut chunks, &mut sync, batch, cb);
            if !accum_zeroed {
                cb.encode_fill(&mut accum, 0);
            }
            self.grouped.encode(
                input,
                input_scales,
                weights,
                tail_biting,
                routes.as_ref().unwrap(),
                Some(&chunks),
                &mut sync,
                &mut intermediates.hidden_output,
                hidden_scales,
                &intermediates.expert_scores,
                &mut accum,
                batch,
                cb,
            );
        } else {
            self.direct.as_ref().unwrap().encode(
                input,
                input_scales,
                weights,
                tail_biting,
                intermediates.expert_ids.as_ref(),
                None,
                &mut sync,
                &mut intermediates.hidden_output,
                hidden_scales,
                &intermediates.expert_scores,
                &mut accum,
                batch,
                cb,
            );
        }
        self.finish.encode(&accum, weights, output, batch, rows_per_token, cb);
        Ok(())
    }
}
