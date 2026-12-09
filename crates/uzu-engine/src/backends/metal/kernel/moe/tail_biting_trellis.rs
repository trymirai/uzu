//! Tail-biting trellis experts (`MoeExpertFormat::TailBitingTrellis`): the staged router, then one GEMV per
//! (token, active expert) pair for each projection, with the trellis rotations around them.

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

/// A GEMV block is 32 lanes of 16 values.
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
            act_type,
            alpha,
            gate_clipping: None,
            up_clipping: None,
            gate_soft_cap: None,
            up_soft_cap: None,
        } = shape.activation
        else {
            panic!("tail-biting trellis experts run plain SwiGLU, got {:?}", shape.activation);
        };
        assert!(act_type == ActivationType::SILU && alpha == 1.0, "tail-biting trellis experts run plain SwiGLU");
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
        let expert_ids = &intermediates.expert_ids;

        // Up: every pair reads its token's rotated input.
        let mut rotated = cb.allocate_scratch_for_shape(&[batch, model], DataType::BF16)?;
        self.rotate_input.encode(
            input,
            weights.input_signs.expect("tail-biting trellis experts need input_signs"),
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
            weights.routed_up_zero_points.expect("tail-biting trellis experts need routed up experts"),
            weights.routed_up_global_scales.expect("tail-biting trellis experts need routed up code_scales"),
            weights.shared_up_weights,
            weights.shared_up_scales,
            weights.shared_up_zero_points,
            weights.shared_up_global_scales,
            expert_ids.as_ref(),
            &rotated,
            &mut up_gate,
            model,
            2 * hidden,
            pairs,
            active,
            cb,
        );
        let up_output_signs = weights.up_output_signs.expect("tail-biting trellis experts need up_output_signs");
        self.rotate_output.encode(
            &mut up_gate,
            up_output_signs,
            Some(expert_ids.as_ref()),
            pairs,
            2 * hidden,
            2 * hidden,
            cb,
        );
        self.activation.encode(&up_gate, &mut intermediates.hidden_output, pairs, hidden, cb);

        // Down: every pair rotates its own hidden row with its expert's signs.
        let mut hidden_rotated = cb.allocate_scratch_for_shape(&[pairs, hidden], DataType::BF16)?;
        self.rotate_hidden.encode(
            &intermediates.hidden_output,
            weights.down_input_signs.expect("tail-biting trellis experts need down_input_signs"),
            Some(expert_ids.as_ref()),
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
            weights.routed_down_zero_points.expect("tail-biting trellis experts need routed down experts"),
            weights.routed_down_global_scales.expect("tail-biting trellis experts need routed down code_scales"),
            weights.shared_down_weights,
            weights.shared_down_scales,
            weights.shared_down_zero_points,
            weights.shared_down_global_scales,
            expert_ids.as_ref(),
            &hidden_rotated,
            &mut down,
            hidden,
            model,
            pairs,
            1,
            cb,
        );
        let down_output_signs = weights.down_output_signs.expect("tail-biting trellis experts need down_output_signs");
        self.rotate_output.encode(&mut down, down_output_signs, Some(expert_ids.as_ref()), pairs, model, model, cb);
        self.combine.encode(&down, &intermediates.expert_scores, output, batch, active, model, cb);
        Ok(())
    }
}
