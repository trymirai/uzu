use crate::{
    backends::{
        common::{BufferMut, CommandBufferEncoding, gpu_types::moe::MoeWeights, kernel::moe::MoeExpertActivation},
        metal::{
            Metal,
            command_buffer::MetalCommandBufferEncoding,
            context::MetalContext,
            error::MetalError,
            kernel::{
                MoeRouterLogitsMetalKernel, MoeSelectExpertsMetalKernel, TailBitingTrellisExpertActivationMetalKernel,
                TailBitingTrellisExpertCombineMetalKernel, TailBitingTrellisExpertGemvMetalKernel,
                TailBitingTrellisRotateInputMetalKernel,
                moe::{MoeIntermediates, MoeShape, ScratchBuffer, staged::moe_matmul},
            },
        },
    },
    data_type::DataType,
};

const GEMV_BLOCK: u32 = 512;

pub(super) struct MoeTailBitingTrellis {
    logits: MoeRouterLogitsMetalKernel,
    select: MoeSelectExpertsMetalKernel,
    rotate_input: TailBitingTrellisRotateInputMetalKernel,
    up_gemv: TailBitingTrellisExpertGemvMetalKernel,
    down_gemv: TailBitingTrellisExpertGemvMetalKernel,
    activation: TailBitingTrellisExpertActivationMetalKernel,
    combine: TailBitingTrellisExpertCombineMetalKernel,
}

impl MoeTailBitingTrellis {
    pub(super) fn new(
        context: &MetalContext,
        shape: &MoeShape,
    ) -> Result<Self, MetalError> {
        assert_eq!(shape.activation, MoeExpertActivation::SWIGLU, "tail-biting trellis experts require plain SwiGLU");
        let (model, hidden) = (shape.model_dim, shape.hidden_dim);
        assert!(model.is_multiple_of(GEMV_BLOCK) && hidden.is_multiple_of(GEMV_BLOCK));
        Ok(Self {
            logits: MoeRouterLogitsMetalKernel::new(
                context,
                moe_matmul(context),
                model,
                shape.num_routed_total_experts,
                shape.has_router_bias,
            )?,
            select: MoeSelectExpertsMetalKernel::new(
                context,
                model,
                shape.num_shared_experts,
                shape.num_routed_total_experts,
                shape.num_routed_active_experts,
                shape.has_shared_gate,
                shape.routing_mode,
                shape.weight_scale,
                false,
            )?,
            rotate_input: TailBitingTrellisRotateInputMetalKernel::new(context, false)?,
            up_gemv: TailBitingTrellisExpertGemvMetalKernel::new(context, shape.num_shared_experts, false)?,
            down_gemv: TailBitingTrellisExpertGemvMetalKernel::new(context, shape.num_shared_experts, true)?,
            activation: TailBitingTrellisExpertActivationMetalKernel::new(context)?,
            combine: TailBitingTrellisExpertCombineMetalKernel::new(context)?,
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
        self.activation.encode(&up_gate, weights, expert_ids, &mut intermediates.hidden_output, pairs, hidden, cb);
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
        self.combine.encode(&down, weights, expert_ids, &intermediates.expert_scores, output, batch, active, model, cb);
        Ok(())
    }
}
