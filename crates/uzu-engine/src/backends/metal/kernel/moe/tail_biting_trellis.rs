use crate::{
    backends::{
        common::{
            BufferMut, CommandBufferEncoding,
            gpu_types::{activation_type::ActivationType, moe::MoeWeights},
            kernel::{matmul::tail_biting_trellis::input_block, moe::MoeExpertActivation},
        },
        metal::{
            Metal,
            command_buffer::MetalCommandBufferEncoding,
            context::MetalContext,
            error::MetalError,
            kernel::{
                MoeRouterLogitsMetalKernel, MoeSelectExpertsMetalKernel, TailBitingTrellisExpertActivationMetalKernel,
                TailBitingTrellisExpertCombineMetalKernel, TailBitingTrellisExpertGemvMetalKernel,
                TailBitingTrellisRotateInputMetalKernel, TailBitingTrellisRotateOutputMetalKernel,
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
    rotate_hidden: TailBitingTrellisRotateInputMetalKernel,
    rotate_output: TailBitingTrellisRotateOutputMetalKernel,
    gemv: TailBitingTrellisExpertGemvMetalKernel,
    activation: TailBitingTrellisExpertActivationMetalKernel,
    combine: TailBitingTrellisExpertCombineMetalKernel,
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
            rotate_input: TailBitingTrellisRotateInputMetalKernel::new(context, input_block(model), false, false)?,
            rotate_hidden: TailBitingTrellisRotateInputMetalKernel::new(context, input_block(hidden), true, false)?,
            rotate_output: TailBitingTrellisRotateOutputMetalKernel::new(context, true)?,
            gemv: TailBitingTrellisExpertGemvMetalKernel::new(context, shape.num_shared_experts)?,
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
        mut intermediates: MoeIntermediates<impl BufferMut<Backend = Metal>>,
        cb: &mut MetalCommandBufferEncoding,
    ) -> Result<(), MetalError> {
        let (model, hidden) = (shape.model_dim, shape.hidden_dim);
        let active = shape.num_active_experts();
        let pairs = batch * active;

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
            None::<&ScratchBuffer>,
            &mut rotated,
            None::<&mut ScratchBuffer>,
            batch,
            model,
            cb,
        );
        let mut up_gate = cb.allocate_scratch_for_shape(&[pairs, 2 * hidden], DataType::BF16)?;
        self.gemv.encode(
            weights.routed_up_weights,
            weights.routed_up_scales,
            weights.routed_up_zero_points.expect("missing routed_up_zero_points"),
            weights.routed_up_global_scales.expect("missing routed_up_global_scales"),
            weights.shared_up_weights,
            weights.shared_up_scales,
            weights.shared_up_zero_points,
            weights.shared_up_global_scales,
            expert_ids,
            &rotated,
            &mut up_gate,
            model,
            2 * hidden,
            pairs,
            active,
            cb,
        );
        self.rotate_output.encode(
            &mut up_gate,
            weights.up_output_signs.expect("missing up_output_signs"),
            Some(expert_ids),
            pairs,
            2 * hidden,
            2 * hidden,
            cb,
        );
        self.activation.encode(&up_gate, &mut intermediates.hidden_output, pairs, hidden, cb);

        let mut hidden_rotated = cb.allocate_scratch_for_shape(&[pairs, hidden], DataType::BF16)?;
        self.rotate_hidden.encode(
            &intermediates.hidden_output,
            weights.down_input_signs.expect("missing down_input_signs"),
            Some(expert_ids),
            &mut hidden_rotated,
            None::<&mut ScratchBuffer>,
            pairs,
            hidden,
            cb,
        );
        let mut down = cb.allocate_scratch_for_shape(&[pairs, model], DataType::BF16)?;
        self.gemv.encode(
            weights.routed_down_weights,
            weights.routed_down_scales,
            weights.routed_down_zero_points.expect("missing routed_down_zero_points"),
            weights.routed_down_global_scales.expect("missing routed_down_global_scales"),
            weights.shared_down_weights,
            weights.shared_down_scales,
            weights.shared_down_zero_points,
            weights.shared_down_global_scales,
            expert_ids,
            &hidden_rotated,
            &mut down,
            hidden,
            model,
            pairs,
            1,
            cb,
        );
        self.rotate_output.encode(
            &mut down,
            weights.down_output_signs.expect("missing down_output_signs"),
            Some(expert_ids),
            pairs,
            model,
            model,
            cb,
        );
        self.combine.encode(&down, &intermediates.expert_scores, output, batch, active, model, cb);
        Ok(())
    }
}
