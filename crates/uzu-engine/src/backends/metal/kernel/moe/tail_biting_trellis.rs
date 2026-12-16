use crate::{
    backends::{
        common::{
            Backend, BufferMut, BufferRef, CommandBufferEncoding, CpuBuffer,
            gpu_types::{activation_type::ActivationType, moe::MoeWeights},
            kernel::{matmul::tail_biting_trellis::input_block, moe::MoeExpertActivation},
        },
        metal::{
            Metal,
            command_buffer::MetalCommandBufferEncoding,
            context::MetalContext,
            error::MetalError,
            kernel::{
                MoeGroupExpertsMetalKernel, MoeRouterLogitsMetalKernel, MoeSelectExpertsMetalKernel,
                TailBitingTrellisExpertActivationMetalKernel, TailBitingTrellisExpertCombineMetalKernel,
                TailBitingTrellisExpertGatherMetalKernel, TailBitingTrellisExpertGemvMetalKernel,
                TailBitingTrellisExpertGroupedGemvMetalKernel, TailBitingTrellisExpertGroupedNaxMetalKernel,
                TailBitingTrellisRotateInputMetalKernel,
                moe::{MoeIntermediates, MoeShape, ScratchBuffer, staged::moe_matmul},
            },
        },
    },
    data_type::DataType,
};

type GlobalGpuBuffer = <Metal as Backend>::GlobalGpuBuffer;

const GEMV_BLOCK: u32 = 512;
// Must match `CHUNK_ROWS` in `moe_tail_biting_trellis.metal`.
const CHUNK_ROWS: u32 = 32;
// Measured on an M5 Pro at Qwen4's shape: per pair is faster for two tokens, as fast for three.
const GROUPED_BATCH: u32 = 4;

// Codes, row scales, `(word offset, code index)` per expert and code scale per expert, routed then shared.
struct Projection<'a> {
    routed: [&'a GlobalGpuBuffer; 4],
    shared: [Option<&'a GlobalGpuBuffer>; 4],
}

impl<'a> Projection<'a> {
    fn up(weights: &MoeWeights<'a, Metal>) -> Self {
        Self {
            routed: [
                weights.routed_up_weights,
                weights.routed_up_scales,
                weights.routed_up_zero_points.expect("missing routed_up_zero_points"),
                weights.routed_up_global_scales.expect("missing routed_up_global_scales"),
            ],
            shared: [
                weights.shared_up_weights,
                weights.shared_up_scales,
                weights.shared_up_zero_points,
                weights.shared_up_global_scales,
            ],
        }
    }

    fn down(weights: &MoeWeights<'a, Metal>) -> Self {
        Self {
            routed: [
                weights.routed_down_weights,
                weights.routed_down_scales,
                weights.routed_down_zero_points.expect("missing routed_down_zero_points"),
                weights.routed_down_global_scales.expect("missing routed_down_global_scales"),
            ],
            shared: [
                weights.shared_down_weights,
                weights.shared_down_scales,
                weights.shared_down_zero_points,
                weights.shared_down_global_scales,
            ],
        }
    }
}

pub(super) struct MoeTailBitingTrellis {
    logits: MoeRouterLogitsMetalKernel,
    select: MoeSelectExpertsMetalKernel,
    rotate_input: TailBitingTrellisRotateInputMetalKernel,
    gemv: TailBitingTrellisExpertGemvMetalKernel,
    activation: TailBitingTrellisExpertActivationMetalKernel,
    combine: TailBitingTrellisExpertCombineMetalKernel,
    grouped: Grouped,
}

struct Grouped {
    select: MoeSelectExpertsMetalKernel,
    group: MoeGroupExpertsMetalKernel,
    rotate_input: TailBitingTrellisRotateInputMetalKernel,
    gather: TailBitingTrellisExpertGatherMetalKernel,
    activation: TailBitingTrellisExpertActivationMetalKernel,
    project_up: GroupedProjection,
    project_down: GroupedProjection,
    combine: TailBitingTrellisExpertCombineMetalKernel,
}

enum GroupedProjection {
    Mxu(TailBitingTrellisExpertGroupedNaxMetalKernel),
    Gemv(TailBitingTrellisExpertGroupedGemvMetalKernel),
}

impl MoeTailBitingTrellis {
    pub(super) fn new(
        context: &MetalContext,
        shape: &MoeShape,
    ) -> Result<Self, MetalError> {
        let MoeExpertActivation {
            act_type: ActivationType::SILU,
            alpha,
            gate_clipping: None,
            up_clipping: None,
            gate_soft_cap: None,
            up_soft_cap: None,
        } = shape.activation
        else {
            panic!("tail-biting trellis experts require plain SwiGLU, got {:?}", shape.activation);
        };
        assert_eq!(alpha, 1.0, "tail-biting trellis experts require alpha == 1.0");
        let (model, hidden) = (shape.model_dim, shape.hidden_dim);
        assert!(model.is_multiple_of(GEMV_BLOCK) && hidden.is_multiple_of(GEMV_BLOCK));
        let select = |record_routes| {
            MoeSelectExpertsMetalKernel::new(
                context,
                model,
                shape.num_shared_experts,
                shape.num_routed_total_experts,
                shape.num_routed_active_experts,
                shape.has_shared_gate,
                shape.routing_mode,
                shape.weight_scale,
                record_routes,
            )
        };
        let shared = shape.num_shared_experts;
        let project = |gather_input| -> Result<_, MetalError> {
            Ok(if context.supports_mxu {
                GroupedProjection::Mxu(TailBitingTrellisExpertGroupedNaxMetalKernel::new(
                    context,
                    shared,
                    gather_input,
                )?)
            } else {
                GroupedProjection::Gemv(TailBitingTrellisExpertGroupedGemvMetalKernel::new(
                    context,
                    shared,
                    gather_input,
                )?)
            })
        };
        Ok(Self {
            logits: MoeRouterLogitsMetalKernel::new(
                context,
                moe_matmul(context),
                model,
                shape.num_routed_total_experts,
                shape.has_router_bias,
            )?,
            select: select(false)?,
            rotate_input: TailBitingTrellisRotateInputMetalKernel::new(context, input_block(model), false)?,
            gemv: TailBitingTrellisExpertGemvMetalKernel::new(context, shared)?,
            activation: TailBitingTrellisExpertActivationMetalKernel::new(context, input_block(hidden), false)?,
            combine: TailBitingTrellisExpertCombineMetalKernel::new(context, false)?,
            grouped: Grouped {
                select: select(true)?,
                group: MoeGroupExpertsMetalKernel::new(context, shared, shape.num_routed_total_experts, CHUNK_ROWS)?,
                rotate_input: TailBitingTrellisRotateInputMetalKernel::new(context, input_block(model), true)?,
                gather: TailBitingTrellisExpertGatherMetalKernel::new(context)?,
                activation: TailBitingTrellisExpertActivationMetalKernel::new(context, input_block(hidden), true)?,
                project_up: project(true)?,
                project_down: project(false)?,
                combine: TailBitingTrellisExpertCombineMetalKernel::new(context, true)?,
            },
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
        let (model, hidden) = (shape.model_dim, shape.hidden_dim);
        let active = shape.num_active_experts();
        let pairs = batch * active;
        if batch >= GROUPED_BATCH {
            return self.encode_grouped(shape, input, weights, output, batch, intermediates, cb);
        }

        let mut logits = cb.allocate_scratch_for_shape(&[batch, shape.num_routed_total_experts], DataType::F32)?;
        self.logits.encode(input, weights.router_weights, weights.router_bias, &mut logits, batch, cb);
        self.select.encode(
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
        let expert_ids = intermediates.expert_ids.as_ref();

        let mut rotated = cb.allocate_scratch_for_shape(&[batch, model], DataType::BF16)?;
        self.rotate_input.encode(
            input,
            weights.input_signs.expect("missing input_signs"),
            &mut rotated,
            None::<&mut ScratchBuffer>,
            batch,
            model,
            cb,
        );
        let mut up_gate = cb.allocate_scratch_for_shape(&[pairs, 2 * hidden], DataType::BF16)?;
        self.encode_gemv(
            &Projection::up(&weights),
            expert_ids,
            &rotated,
            &mut up_gate,
            model,
            2 * hidden,
            pairs,
            active,
            cb,
        );
        self.activation.encode(
            &up_gate,
            weights.up_output_signs.expect("missing up_output_signs"),
            weights.down_input_signs.expect("missing down_input_signs"),
            expert_ids,
            &mut intermediates.hidden_output,
            None::<&mut ScratchBuffer>,
            pairs,
            hidden,
            cb,
        );
        let mut down = cb.allocate_scratch_for_shape(&[pairs, model], DataType::BF16)?;
        self.encode_gemv(
            &Projection::down(&weights),
            expert_ids,
            &intermediates.hidden_output,
            &mut down,
            hidden,
            model,
            pairs,
            1,
            cb,
        );
        self.combine.encode(
            &down,
            weights.down_output_signs.expect("missing down_output_signs"),
            expert_ids,
            &intermediates.expert_scores,
            None::<&ScratchBuffer>,
            output,
            batch,
            active,
            model,
            cb,
        );
        Ok(())
    }

    fn encode_gemv(
        &self,
        projection: &Projection,
        expert_ids: impl BufferRef<Metal>,
        input: impl BufferRef<Metal>,
        output: &mut ScratchBuffer,
        in_dim: u32,
        out_dim: u32,
        pairs: u32,
        pairs_per_input_row: u32,
        cb: &mut MetalCommandBufferEncoding,
    ) {
        let [codes, scales, experts, code_scales] = projection.routed;
        let [shared_codes, shared_scales, shared_experts, shared_code_scales] = projection.shared;
        self.gemv.encode(
            codes,
            scales,
            experts,
            code_scales,
            shared_codes,
            shared_scales,
            shared_experts,
            shared_code_scales,
            expert_ids,
            input,
            output,
            in_dim,
            out_dim,
            pairs,
            pairs_per_input_row,
            cb,
        );
    }

    fn encode_grouped(
        &self,
        shape: &MoeShape,
        input: &ScratchBuffer,
        weights: MoeWeights<'_, Metal>,
        output: &mut ScratchBuffer,
        batch: u32,
        mut intermediates: MoeIntermediates<impl BufferMut<Metal>>,
        cb: &mut MetalCommandBufferEncoding,
    ) -> Result<(), MetalError> {
        let Grouped {
            select,
            group,
            rotate_input,
            gather,
            activation,
            project_up,
            project_down,
            combine,
        } = &self.grouped;
        let (model, hidden) = (shape.model_dim, shape.hidden_dim);
        let (shared, routed) = (shape.num_shared_experts, shape.num_routed_total_experts);
        let active = shape.num_active_experts();
        // Each expert with routes has one partial chunk at most.
        let routed_pairs = batch * shape.num_routed_active_experts;
        let nonempty = routed.min(routed_pairs);
        let routed_chunks = nonempty + (routed_pairs - nonempty) / CHUNK_ROWS;
        let chunks_total = shared * batch.div_ceil(CHUNK_ROWS) + routed_chunks;
        let rows = batch * active;

        let mut logits = cb.allocate_scratch_for_shape(&[batch, routed], DataType::F32)?;
        self.logits.encode(input, weights.router_weights, weights.router_bias, &mut logits, batch, cb);
        // StagedSync (three 64-byte cache lines, `chunk_count` first) + per-expert counts.
        let mut sync = cb.allocate_constant((3 * 16 + routed as usize) * size_of::<u32>())?;
        sync.as_slice_mut::<u32>().fill(0);
        let mut routes = cb.allocate_scratch_for_shape(&[routed, batch], DataType::U32)?;
        select.encode(
            input,
            weights,
            &mut logits,
            intermediates.expert_ids.reborrow(),
            &mut intermediates.expert_scores,
            Some(&mut routes),
            Some(&mut sync),
            batch,
            cb,
        );
        let mut routed_chunk_list = cb.allocate_scratch_for_shape(&[routed_chunks, 3], DataType::U32)?;
        group.encode(&mut routed_chunk_list, &mut sync, batch, cb);

        let mut rotated = cb.allocate_scratch_for_shape(&[batch, model], DataType::BF16)?;
        let mut rotated_sums = cb.allocate_scratch_for_shape(&[batch, model / 32], DataType::F32)?;
        rotate_input.encode(
            input,
            weights.input_signs.expect("missing input_signs"),
            &mut rotated,
            Some(&mut rotated_sums),
            batch,
            model,
            cb,
        );
        let mut sorted_experts = cb.allocate_scratch_for_shape(&[rows], DataType::U32)?;
        let mut sorted_tokens = cb.allocate_scratch_for_shape(&[rows], DataType::U32)?;
        let mut pair_rows = cb.allocate_scratch_for_shape(&[batch, active], DataType::U32)?;
        let mut chunks = cb.allocate_scratch_for_shape(&[chunks_total, 3], DataType::U32)?;
        let mut next_row = cb.allocate_constant(size_of::<u32>())?;
        next_row.as_slice_mut::<u32>().fill(0);
        gather.encode(
            &routes,
            &routed_chunk_list,
            &sync,
            &mut next_row,
            &mut sorted_experts,
            &mut sorted_tokens,
            &mut pair_rows,
            &mut chunks,
            batch,
            active,
            shared,
            chunks_total,
            cb,
        );

        let mut up_gate = cb.allocate_scratch_for_shape(&[rows, 2 * hidden], DataType::BF16)?;
        encode_grouped_projection(
            project_up,
            &Projection::up(&weights),
            &chunks,
            Some(&sorted_tokens),
            &rotated,
            &rotated_sums,
            &mut up_gate,
            model,
            2 * hidden,
            chunks_total,
            cb,
        );
        let mut hidden_sums = cb.allocate_scratch_for_shape(&[rows, hidden / 32], DataType::F32)?;
        activation.encode(
            &up_gate,
            weights.up_output_signs.expect("missing up_output_signs"),
            weights.down_input_signs.expect("missing down_input_signs"),
            &sorted_experts,
            &mut intermediates.hidden_output,
            Some(&mut hidden_sums),
            rows,
            hidden,
            cb,
        );
        let mut down = cb.allocate_scratch_for_shape(&[rows, model], DataType::BF16)?;
        encode_grouped_projection(
            project_down,
            &Projection::down(&weights),
            &chunks,
            None,
            &intermediates.hidden_output,
            &hidden_sums,
            &mut down,
            hidden,
            model,
            chunks_total,
            cb,
        );
        combine.encode(
            &down,
            weights.down_output_signs.expect("missing down_output_signs"),
            intermediates.expert_ids.as_ref(),
            &intermediates.expert_scores,
            Some(&pair_rows),
            output,
            batch,
            active,
            model,
            cb,
        );
        Ok(())
    }
}

fn encode_grouped_projection(
    project: &GroupedProjection,
    projection: &Projection,
    chunks: &ScratchBuffer,
    input_rows: Option<&ScratchBuffer>,
    input: impl BufferRef<Metal>,
    sums: &ScratchBuffer,
    output: &mut ScratchBuffer,
    in_dim: u32,
    out_dim: u32,
    chunks_total: u32,
    cb: &mut MetalCommandBufferEncoding,
) {
    let [codes, scales, experts, code_scales] = projection.routed;
    let [shared_codes, shared_scales, shared_experts, shared_code_scales] = projection.shared;
    match project {
        GroupedProjection::Mxu(nax) => nax.encode(
            codes,
            scales,
            experts,
            code_scales,
            shared_codes,
            shared_scales,
            shared_experts,
            shared_code_scales,
            chunks,
            input_rows,
            input,
            sums,
            output,
            in_dim,
            out_dim,
            chunks_total,
            cb,
        ),
        GroupedProjection::Gemv(gemv) => gemv.encode(
            codes,
            scales,
            experts,
            code_scales,
            shared_codes,
            shared_scales,
            shared_experts,
            shared_code_scales,
            chunks,
            input_rows,
            input,
            sums,
            output,
            in_dim,
            out_dim,
            chunks_total,
            cb,
        ),
    }
}
