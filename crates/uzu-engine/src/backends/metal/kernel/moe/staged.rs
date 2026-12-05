use crate::{
    backends::{
        common::{
            BufferMut, BufferRef, CommandBufferEncoding,
            gpu_types::moe::{MoeExpertFormat, MoeWeights},
        },
        metal::{
            Metal,
            command_buffer::MetalCommandBufferEncoding,
            context::MetalContext,
            error::MetalError,
            kernel::{
                MoeDownMetalKernel, MoeGateUpMetalKernel, MoeGroupExpertsMetalKernel, MoeOutputMetalKernel,
                MoeRouterLogitsMetalKernel, MoeSelectExpertsMetalKernel, MoeTrellisRotateInPlaceMetalKernel,
                MoeTrellisRotateMetalKernel,
                moe::{MoeIntermediates, MoeShape, ScratchBuffer},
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
        input_sums: Option<&ScratchBuffer>,
        weights: MoeWeights<'_, Metal>,
        routes: impl BufferRef<Backend = Metal>,
        hidden_output: &mut ScratchBuffer,
        hidden_rotate: Option<&MoeTrellisRotateInPlaceMetalKernel>,
        hidden_rows: u32,
        expert_scores: &ScratchBuffer,
        accum: &mut ScratchBuffer,
        batch: u32,
        work: u32,
        cb: &mut MetalCommandBufferEncoding,
    ) -> Result<(), MetalError> {
        self.gate_up.encode(input, weights, routes, input_sums, &mut *hidden_output, batch, work, cb);
        let hidden_sums = if let Some(rotate) = hidden_rotate {
            let mut sums = cb.allocate_scratch_for_shape(&[hidden_rows, 4], DataType::F32)?;
            rotate.encode(
                &mut *hidden_output,
                weights.down_input_signs.expect("trellis down_input_signs"),
                &mut sums,
                hidden_rows,
                cb,
            );
            Some(sums)
        } else {
            None
        };
        self.down.encode(&*hidden_output, weights, routes, expert_scores, hidden_sums.as_ref(), accum, batch, work, cb);
        Ok(())
    }
}

pub(super) struct MoeStaged {
    logits: MoeRouterLogitsMetalKernel,
    select: MoeSelectExpertsMetalKernel,
    group: MoeGroupExpertsMetalKernel,
    trellis_rotate_in: Option<MoeTrellisRotateMetalKernel>,
    trellis_rotate_hidden: Option<MoeTrellisRotateInPlaceMetalKernel>,
    direct: Projections,
    grouped: Projections,
    panel_tokens: u32,
    finish: MoeOutputMetalKernel,
}

impl MoeStaged {
    pub(super) fn new(
        context: &MetalContext,
        shape: &MoeShape,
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
        let projections = |panel_tokens| -> Result<Projections, MetalError> {
            Ok(Projections {
                gate_up: MoeGateUpMetalKernel::new(
                    context,
                    model,
                    hidden,
                    shared,
                    active,
                    format,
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
                    panel_tokens,
                )?,
                down: MoeDownMetalKernel::new(context, model, hidden, shared, active, format, panel_tokens)?,
            })
        };
        let trellis = format == MoeExpertFormat::MiraiS;
        let trellis_rotate_in = trellis.then(|| MoeTrellisRotateMetalKernel::new(context, model)).transpose()?;
        let trellis_rotate_hidden =
            trellis.then(|| MoeTrellisRotateInPlaceMetalKernel::new(context, hidden)).transpose()?;
        // Each panel contains sixteen routed tokens per expert on average, enough for two SIMD matrix tiles.
        let panel_tokens = (16 * routed).div_ceil(top_k.max(1));
        Ok(Self {
            logits: MoeRouterLogitsMetalKernel::new(context, model, routed, shape.has_router_bias)?,
            select: MoeSelectExpertsMetalKernel::new(
                context,
                model,
                shared,
                routed,
                top_k,
                shape.has_shared_gate,
                shape.routing_mode,
                shape.weight_scale,
            )?,
            group: MoeGroupExpertsMetalKernel::new(context, shared, active, routed)?,
            trellis_rotate_in,
            trellis_rotate_hidden,
            direct: projections(0)?,
            grouped: projections(panel_tokens)?,
            panel_tokens,
            finish: MoeOutputMetalKernel::new(context, model, format)?,
        })
    }

    pub(super) fn encode(
        &self,
        shape: &MoeShape,
        input: &ScratchBuffer,
        weights: MoeWeights<'_, Metal>,
        output: &mut ScratchBuffer,
        batch: u32,
        mut intermediates: MoeIntermediates<impl BufferMut<Backend = Metal>>,
        cb: &mut MetalCommandBufferEncoding,
    ) -> Result<(), MetalError> {
        let routed = shape.num_routed_total_experts;
        let mut logits = cb.allocate_scratch_for_shape(&[batch, routed], DataType::F32)?;
        self.logits.encode(input, weights.router_weights, weights.router_bias, &mut logits, batch, cb);
        self.select.encode(
            input,
            weights,
            &mut logits,
            intermediates.expert_ids.reborrow(),
            &mut intermediates.expert_scores,
            batch,
            cb,
        );

        let rotated = if let Some(rotate) = &self.trellis_rotate_in {
            let mut rotated_input = cb.allocate_scratch_for_shape(&[batch, shape.model_dim], DataType::BF16)?;
            let mut rotated_sums = cb.allocate_scratch_for_shape(&[batch, 4], DataType::F32)?;
            rotate.encode(
                input,
                weights.input_signs.expect("trellis input_signs"),
                &mut rotated_input,
                &mut rotated_sums,
                batch,
                cb,
            );
            Some((rotated_input, rotated_sums))
        } else {
            None
        };
        let (expert_input, input_sums) = match &rotated {
            Some((rotated_input, rotated_sums)) => (rotated_input, Some(rotated_sums)),
            None => (input, None),
        };

        let active = shape.num_active_experts();
        let hidden_rows = batch * active;
        let grouped = batch > 1 && batch * active >= 2 * (routed + shape.num_shared_experts);
        let rows_per_token = if grouped {
            1
        } else {
            active
        };
        let mut accum = cb.allocate_scratch_for_shape(&[batch, rows_per_token, shape.model_dim], DataType::F32)?;
        if grouped {
            let panels = batch.div_ceil(self.panel_tokens);
            let mut lists = cb.allocate_scratch_for_shape(&[routed, batch + panels], DataType::U32)?;
            self.group.encode(intermediates.expert_ids.as_ref(), &mut lists, batch, self.panel_tokens, cb);
            cb.encode_fill(&mut accum, 0);
            let work = shape.num_shared_experts * batch.div_ceil(16) + routed * panels;
            self.grouped.encode(
                expert_input,
                input_sums,
                weights,
                &lists,
                &mut intermediates.hidden_output,
                self.trellis_rotate_hidden.as_ref(),
                hidden_rows,
                &intermediates.expert_scores,
                &mut accum,
                batch,
                work,
                cb,
            )?;
        } else {
            self.direct.encode(
                expert_input,
                input_sums,
                weights,
                intermediates.expert_ids.as_ref(),
                &mut intermediates.hidden_output,
                self.trellis_rotate_hidden.as_ref(),
                hidden_rows,
                &intermediates.expert_scores,
                &mut accum,
                batch,
                hidden_rows,
                cb,
            )?;
        }
        self.finish.encode(&accum, weights, output, batch, rows_per_token, cb);
        Ok(())
    }
}
