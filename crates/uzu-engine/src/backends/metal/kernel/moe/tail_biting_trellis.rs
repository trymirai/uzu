use crate::{
    backends::{
        common::{
            BufferMut, CommandBufferEncoding, CpuBuffer, gpu_types::moe::MoeWeights, kernel::moe::MoeExpertActivation,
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
                TailBitingTrellisExpertGroupedMetalKernel, TailBitingTrellisRotateInputMetalKernel,
                moe::{MoeIntermediates, MoeShape, ScratchBuffer, staged::moe_matmul},
            },
        },
    },
    data_type::DataType,
};

const GEMV_BLOCK: u32 = 512;
// Must match `CHUNK_ROWS` in `moe_tail_biting_trellis.metal`.
const CHUNK_ROWS: u32 = 32;
// Measured on an M5 Pro at Qwen4's shape: per pair is faster for two tokens, as fast for three.
const GROUPED_BATCH: u32 = 4;

pub(super) struct MoeTailBitingTrellis {
    logits: MoeRouterLogitsMetalKernel,
    select: MoeSelectExpertsMetalKernel,
    rotate_input: TailBitingTrellisRotateInputMetalKernel,
    up_gemv: TailBitingTrellisExpertGemvMetalKernel,
    down_gemv: TailBitingTrellisExpertGemvMetalKernel,
    activation: TailBitingTrellisExpertActivationMetalKernel,
    combine: TailBitingTrellisExpertCombineMetalKernel,
    grouped_select: MoeSelectExpertsMetalKernel,
    group: MoeGroupExpertsMetalKernel,
    grouped_rotate_input: TailBitingTrellisRotateInputMetalKernel,
    gather: TailBitingTrellisExpertGatherMetalKernel,
    grouped_activation: TailBitingTrellisExpertActivationMetalKernel,
    project_up: TailBitingTrellisExpertGroupedMetalKernel,
    project_down: TailBitingTrellisExpertGroupedMetalKernel,
    grouped_combine: TailBitingTrellisExpertCombineMetalKernel,
}

impl MoeTailBitingTrellis {
    pub(super) fn new(
        context: &MetalContext,
        shape: &MoeShape,
    ) -> Result<Self, MetalError> {
        assert_eq!(shape.activation, MoeExpertActivation::SWIGLU, "tail-biting trellis experts require plain SwiGLU");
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
        Ok(Self {
            logits: MoeRouterLogitsMetalKernel::new(
                context,
                moe_matmul(context),
                model,
                shape.num_routed_total_experts,
                shape.has_router_bias,
            )?,
            select: select(false)?,
            rotate_input: TailBitingTrellisRotateInputMetalKernel::new(context, false)?,
            up_gemv: TailBitingTrellisExpertGemvMetalKernel::new(context, shared, false)?,
            down_gemv: TailBitingTrellisExpertGemvMetalKernel::new(context, shared, true)?,
            activation: TailBitingTrellisExpertActivationMetalKernel::new(context, false)?,
            combine: TailBitingTrellisExpertCombineMetalKernel::new(context, false)?,
            grouped_select: select(true)?,
            group: MoeGroupExpertsMetalKernel::new(context, shared, shape.num_routed_total_experts, CHUNK_ROWS)?,
            grouped_rotate_input: TailBitingTrellisRotateInputMetalKernel::new(context, true)?,
            gather: TailBitingTrellisExpertGatherMetalKernel::new(context)?,
            grouped_activation: TailBitingTrellisExpertActivationMetalKernel::new(context, true)?,
            project_up: TailBitingTrellisExpertGroupedMetalKernel::new(context, shared, false)?,
            project_down: TailBitingTrellisExpertGroupedMetalKernel::new(context, shared, true)?,
            grouped_combine: TailBitingTrellisExpertCombineMetalKernel::new(context, true)?,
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
        let mut logits = cb.allocate_scratch_for_shape(&[batch, shape.num_routed_total_experts], DataType::F32)?;
        self.logits.encode(input, weights.router_weights, weights.router_bias, &mut logits, batch, cb);
        if batch >= GROUPED_BATCH {
            return self.encode_grouped(shape, input, weights, &mut logits, output, batch, intermediates, cb);
        }

        let (model, hidden) = (shape.model_dim, shape.hidden_dim);
        let active = shape.num_active_experts();
        let pairs = batch * active;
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
        self.up_gemv.encode(weights, expert_ids, &rotated, &mut up_gate, model, 2 * hidden, pairs, active, cb);
        self.activation.encode(
            &up_gate,
            weights,
            expert_ids,
            &mut intermediates.hidden_output,
            None::<&mut ScratchBuffer>,
            pairs,
            hidden,
            cb,
        );
        let mut down = cb.allocate_scratch_for_shape(&[pairs, model], DataType::BF16)?;
        self.down_gemv.encode(
            weights,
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
            weights,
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
    fn encode_grouped(
        &self,
        shape: &MoeShape,
        input: &ScratchBuffer,
        weights: MoeWeights<'_, Metal>,
        logits: &mut ScratchBuffer,
        output: &mut ScratchBuffer,
        batch: u32,
        mut intermediates: MoeIntermediates<impl BufferMut<Metal>>,
        cb: &mut MetalCommandBufferEncoding,
    ) -> Result<(), MetalError> {
        let (model, hidden) = (shape.model_dim, shape.hidden_dim);
        let (shared, routed) = (shape.num_shared_experts, shape.num_routed_total_experts);
        let active = shape.num_active_experts();
        // Each expert with routes has one partial chunk at most.
        let routed_pairs = batch * shape.num_routed_active_experts;
        let nonempty = routed.min(routed_pairs);
        let routed_chunks = nonempty + (routed_pairs - nonempty) / CHUNK_ROWS;
        let chunks_total = shared * batch.div_ceil(CHUNK_ROWS) + routed_chunks;
        let rows = batch * active;

        // StagedSync (three 64-byte cache lines: `chunk_count`, reused `next_row`, unused) + per-expert counts.
        let mut sync = cb.allocate_constant((3 * 16 + routed as usize) * size_of::<u32>())?;
        sync.as_slice_mut::<u32>().fill(0);
        let mut routes = cb.allocate_scratch_for_shape(&[routed, batch], DataType::U32)?;
        self.grouped_select.encode(
            input,
            weights,
            logits,
            intermediates.expert_ids.reborrow(),
            &mut intermediates.expert_scores,
            Some(&mut routes),
            Some(&mut sync),
            batch,
            cb,
        );
        let mut routed_chunk_list = cb.allocate_scratch_for_shape(&[routed_chunks, 3], DataType::U32)?;
        self.group.encode(&mut routed_chunk_list, &mut sync, batch, cb);

        let mut rotated = cb.allocate_scratch_for_shape(&[batch, model], DataType::BF16)?;
        let mut rotated_sums = cb.allocate_scratch_for_shape(&[batch, model / 32], DataType::F32)?;
        self.grouped_rotate_input.encode(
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
        self.gather.encode(
            &routes,
            &routed_chunk_list,
            &mut sync,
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
        self.project_up.encode(
            weights,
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
        self.grouped_activation.encode(
            &up_gate,
            weights,
            &sorted_experts,
            &mut intermediates.hidden_output,
            Some(&mut hidden_sums),
            rows,
            hidden,
            cb,
        );
        let mut down = cb.allocate_scratch_for_shape(&[rows, model], DataType::BF16)?;
        self.project_down.encode(
            weights,
            &chunks,
            None::<&ScratchBuffer>,
            &intermediates.hidden_output,
            &hidden_sums,
            &mut down,
            hidden,
            model,
            chunks_total,
            cb,
        );
        self.grouped_combine.encode(
            &down,
            weights,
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
