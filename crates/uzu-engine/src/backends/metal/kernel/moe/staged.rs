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
                MoeDownMetalKernel, MoeGateUpDirectMetalKernel, MoeGateUpMetalKernel, MoeGroupExpertsMetalKernel,
                MoeOutputMetalKernel, MoeQuantizeInputMetalKernel, MoeRouterLogitsMetalKernel,
                MoeSelectExpertsMetalKernel, MoeTrellisRotateInPlaceMetalKernel, MoeTrellisRotateMetalKernel,
                moe::{MoeIntermediates, MoeShape, ScratchBuffer},
            },
        },
    },
    data_type::DataType,
};

const DIRECT_GATE_UP_1024_BATCH: u32 = 1024;
const DIRECT_GATE_UP_1536_BATCH: u32 = 1536;
const DIRECT_GATE_UP_MEDIUM_MIN_BATCH: u32 = 768;
const DIRECT_GATE_UP_MEDIUM_MAX_BATCH: u32 = 832;
// floor((8 * batch + 31 * 256) / 32) routed chunks plus ceil(batch / 32) shared chunks, times 8 stripes.
const DIRECT_GATE_UP_1024_WORKERS: u32 = 4288;
const DIRECT_GATE_UP_1536_WORKERS: u32 = 5440;
const DIRECT_GATE_UP_MEDIUM_WORKERS: u32 = 3856;
const DIRECT_GATE_UP_CORES: u32 = 40;

struct Projections {
    gate_up: MoeGateUpMetalKernel,
    gate_up_direct_medium: Option<MoeGateUpDirectMetalKernel>,
    gate_up_direct_1024: Option<MoeGateUpDirectMetalKernel>,
    gate_up_direct_1536: Option<MoeGateUpDirectMetalKernel>,
    down: MoeDownMetalKernel,
}

impl Projections {
    fn encode(
        &self,
        input: &ScratchBuffer,
        input_scales: Option<&ScratchBuffer>,
        input_sums: Option<&ScratchBuffer>,
        weights: MoeWeights<'_, Metal>,
        routes: impl BufferRef<Backend = Metal>,
        chunks: Option<&ScratchBuffer>,
        mut sync: impl BufferMut<Backend = Metal>,
        hidden_output: &mut ScratchBuffer,
        mut hidden_scales: Option<&mut ScratchBuffer>,
        hidden_rotate: Option<&MoeTrellisRotateInPlaceMetalKernel>,
        hidden_rows: u32,
        expert_scores: &ScratchBuffer,
        accum: &mut ScratchBuffer,
        batch: u32,
        prefill: bool,
        cb: &mut MetalCommandBufferEncoding,
    ) -> Result<(), MetalError> {
        let direct_gate_up = if prefill {
            match batch {
                DIRECT_GATE_UP_MEDIUM_MIN_BATCH..=DIRECT_GATE_UP_MEDIUM_MAX_BATCH => {
                    self.gate_up_direct_medium.as_ref().map(|kernel| (kernel, Some(batch)))
                },
                DIRECT_GATE_UP_1024_BATCH => self.gate_up_direct_1024.as_ref().map(|kernel| (kernel, None)),
                DIRECT_GATE_UP_1536_BATCH => self.gate_up_direct_1536.as_ref().map(|kernel| (kernel, None)),
                _ => None,
            }
        } else {
            None
        };
        if let Some((gate_up, batch_size)) = direct_gate_up {
            gate_up.encode(
                input,
                weights,
                routes,
                chunks.expect("grouped route chunks"),
                sync.reborrow(),
                input_scales.expect("grouped A8 input scales"),
                &mut *hidden_output,
                hidden_scales.as_deref_mut().expect("grouped A8 output scales"),
                batch_size,
                cb,
            );
        } else {
            self.gate_up.encode(
                input,
                weights,
                routes,
                chunks,
                sync.reborrow(),
                input_scales,
                input_sums,
                &mut *hidden_output,
                hidden_scales.as_deref_mut(),
                batch,
                cb,
            );
        }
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
        self.down.encode(
            &*hidden_output,
            weights,
            routes,
            chunks,
            sync.reborrow(),
            expert_scores,
            hidden_scales.as_deref(),
            hidden_sums.as_ref(),
            accum,
            batch,
            cb,
        );
        Ok(())
    }
}

pub(super) struct MoeStaged {
    chunk_size: u32,
    logits: MoeRouterLogitsMetalKernel,
    select_direct: Option<MoeSelectExpertsMetalKernel>,
    select_grouped: MoeSelectExpertsMetalKernel,
    group: MoeGroupExpertsMetalKernel,
    quantize_in: Option<MoeQuantizeInputMetalKernel>,
    trellis_rotate_in: Option<MoeTrellisRotateMetalKernel>,
    trellis_rotate_hidden: Option<MoeTrellisRotateInPlaceMetalKernel>,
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
            let direct_gate_up = grouped
                && context.gpu_core_count == DIRECT_GATE_UP_CORES
                && context.device_name.contains("M5")
                && !context.supports_mxu_narrow_tile_sizes
                && model == 2048
                && hidden == 512
                && shared == 1
                && shape.num_routed_active_experts == 8
                && routed == 256
                && format == MoeExpertFormat::MiraiM
                && int8_mxu
                && matmul == MoeMatmul::Mxu16x16x16;
            let make_direct_gate_up = |batch, workers| {
                direct_gate_up
                    .then(|| {
                        MoeGateUpDirectMetalKernel::new(
                            context,
                            model,
                            hidden,
                            shared,
                            active,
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
                            workers,
                            batch,
                        )
                    })
                    .transpose()
            };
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
                gate_up_direct_medium: make_direct_gate_up(0, DIRECT_GATE_UP_MEDIUM_WORKERS)?,
                gate_up_direct_1024: make_direct_gate_up(DIRECT_GATE_UP_1024_BATCH, DIRECT_GATE_UP_1024_WORKERS)?,
                gate_up_direct_1536: make_direct_gate_up(DIRECT_GATE_UP_1536_BATCH, DIRECT_GATE_UP_1536_WORKERS)?,
                down: MoeDownMetalKernel::new(
                    context, matmul, model, hidden, shared, active, format, int8_mxu, grouped,
                )?,
            })
        };
        let quantize_in = int8_mxu.then(|| MoeQuantizeInputMetalKernel::new(context, model)).transpose()?;
        let trellis = format == MoeExpertFormat::MiraiS;
        let trellis_rotate_in = trellis.then(|| MoeTrellisRotateMetalKernel::new(context, model)).transpose()?;
        let trellis_rotate_hidden =
            trellis.then(|| MoeTrellisRotateInPlaceMetalKernel::new(context, hidden)).transpose()?;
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
            trellis_rotate_in,
            trellis_rotate_hidden,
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
        prefill: bool,
        mut intermediates: MoeIntermediates<impl BufferMut<Backend = Metal>>,
        cb: &mut MetalCommandBufferEncoding,
    ) -> Result<(), MetalError> {
        let routed = shape.num_routed_total_experts;
        let active = shape.num_active_experts();
        let hidden_rows = batch * active;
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

        let quantized = if let Some(quantize) = &self.quantize_in {
            let mut q_in = cb.allocate_scratch_for_shape(&[batch, shape.model_dim], DataType::I8)?;
            let mut q_sc = cb.allocate_scratch_for_shape(&[batch, (shape.model_dim / 64) * 2], DataType::F32)?;
            // (hidden_dim / 64) float2 (scale, -a_sum) pairs per active expert row.
            let h_sc = cb.allocate_scratch_for_shape(&[batch, active, shape.hidden_dim / 32], DataType::F32)?;
            quantize.encode(input, &mut q_in, &mut q_sc, &mut accum, batch, cb);
            Some((q_in, q_sc, h_sc))
        } else {
            None
        };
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

        let (mut quantized_in, quantized_scales, mut hidden_scales) = match quantized {
            Some((q_in, q_sc, h_sc)) => (Some(q_in), Some(q_sc), Some(h_sc)),
            None => (None, None, None),
        };
        let (expert_input, input_sums) = if let Some(q_in) = quantized_in.as_mut() {
            (&*q_in, None)
        } else if let Some((rotated_input, rotated_sums)) = &rotated {
            (rotated_input, Some(rotated_sums))
        } else {
            (input, None)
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
                expert_input,
                quantized_scales.as_ref(),
                input_sums,
                weights,
                routes.as_ref().unwrap(),
                Some(&chunks),
                &mut sync,
                &mut intermediates.hidden_output,
                hidden_scales.as_mut(),
                self.trellis_rotate_hidden.as_ref(),
                hidden_rows,
                &intermediates.expert_scores,
                &mut accum,
                batch,
                prefill,
                cb,
            )?;
        } else {
            self.direct.as_ref().unwrap().encode(
                expert_input,
                quantized_scales.as_ref(),
                input_sums,
                weights,
                intermediates.expert_ids.as_ref(),
                None,
                &mut sync,
                &mut intermediates.hidden_output,
                hidden_scales.as_mut(),
                self.trellis_rotate_hidden.as_ref(),
                hidden_rows,
                &intermediates.expert_scores,
                &mut accum,
                batch,
                prefill,
                cb,
            )?;
        }
        self.finish.encode(&accum, weights, output, batch, rows_per_token, cb);
        Ok(())
    }
}
