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
            gpu_types::moe::MoeMatmul,
            kernel::{
                MoeDownMetalKernel, MoeGateUpMetalKernel, MoeGroupExpertsMetalKernel, MoeOutputMetalKernel,
                MoeQuantizeInputMetalKernel, MoeRouterLogitsMetalKernel, MoeSelectExpertsMetalKernel,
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
        input_scales: Option<&ScratchBuffer>,
        weights: MoeWeights<'_, Metal>,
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
    logits: MoeRouterLogitsMetalKernel,
    select_direct: Option<MoeSelectExpertsMetalKernel>,
    select_grouped: MoeSelectExpertsMetalKernel,
    group: MoeGroupExpertsMetalKernel,
    quantize_in: Option<MoeQuantizeInputMetalKernel>,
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
        let matmul = if context.supports_mxu_narrow_tile_sizes {
            MoeMatmul::Mxu8x16x16
        } else if context.supports_mxu {
            MoeMatmul::Mxu16x16x16
        } else {
            MoeMatmul::SimdMat8x8x8
        };
        let int8_mxu = matmul.is_mxu()
            && format == MoeExpertFormat::MiraiM
            && model.is_multiple_of(64)
            && hidden.is_multiple_of(64);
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
        let quantize_in = int8_mxu.then(|| MoeQuantizeInputMetalKernel::new(context, model)).transpose()?;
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
            logits: MoeRouterLogitsMetalKernel::new(context, matmul, model, routed, shape.has_router_bias)?,
            select_direct: needs_direct.then(|| select(false)).transpose()?,
            select_grouped: select(true)?,
            group: MoeGroupExpertsMetalKernel::new(context, shared, routed, chunk_size)?,
            quantize_in,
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
        output: &mut ScratchBuffer,
        batch: u32,
        mut intermediates: MoeIntermediates<impl BufferMut<Metal>>,
        cb: &mut MetalCommandBufferEncoding,
    ) -> Result<(), MetalError> {
        let routed = shape.num_routed_total_experts;
        let active = shape.num_active_experts();
        let grouped = self.direct.is_none() || (batch > 1 && batch * active >= 2 * (routed + shape.num_shared_experts));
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
        if grouped {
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

        let (mut quantized, mut input_scales, mut hidden_scales);
        let (input, input_scales, hidden_scales) = if let Some(quantize) = &self.quantize_in {
            quantized = cb.allocate_scratch_for_shape(&[batch, shape.model_dim], DataType::I8)?;
            input_scales = cb.allocate_scratch_for_shape(&[batch, (shape.model_dim / 64) * 2], DataType::F32)?;
            // (hidden_dim / 64) float2 (scale, -a_sum) pairs per active expert row.
            hidden_scales = cb.allocate_scratch_for_shape(&[batch, active, shape.hidden_dim / 32], DataType::F32)?;
            quantize.encode(input, &mut quantized, &mut input_scales, &mut accum, batch, cb);
            (&quantized, Some(&input_scales), Some(&mut hidden_scales))
        } else {
            (input, None, None)
        };

        if grouped {
            let pairs = batch as usize * shape.num_routed_active_experts as usize;
            let nonempty = (routed as usize).min(pairs);
            let max_chunks = nonempty + (pairs - nonempty) / self.chunk_size as usize;
            let mut chunks = cb.allocate_scratch(max_chunks.max(1) * 3 * size_of::<u32>())?;
            self.group.encode(&mut chunks, &mut sync, batch, cb);
            if self.quantize_in.is_none() {
                cb.encode_fill(&mut accum, 0);
            }
            self.grouped.encode(
                input,
                input_scales,
                weights,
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
