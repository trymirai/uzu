use crate::{
    backends::{
        common::{
            Backend, CommandBufferEncoding,
            gpu_types::{
                hadamard_order::HADAMARD_TRANSFORM_BLOCK_SIZE,
                moe::{MoeExpertFormat, MoeRoutingMode, MoeWeights},
            },
            kernel::moe::{MoeExpertActivation, MoeKernel},
        },
        vulkan::{
            Error, VkCommandBufferEncoding, VkContext, Vulkan,
            kernel::{
                MoeDownVulkanKernel, MoeRotateVulkanKernel, MoeRouterLogitsVulkanKernel, MoeSelectExpertsVulkanKernel,
                MoeUpGateVulkanKernel,
            },
        },
    },
    data_type::DataType,
};

type ScratchBuffer = <Vulkan as Backend>::ScratchBuffer;

pub struct VkMoeKernel {
    model_dim: u32,
    hidden_dim: u32,
    num_shared_experts: u32,
    num_routed_total_experts: u32,
    num_routed_active_experts: u32,
    weight_scale: f32,
    activation: MoeExpertActivation,
    logits: MoeRouterLogitsVulkanKernel,
    select: MoeSelectExpertsVulkanKernel,
    // MiraiS rotates the input rows and the hidden rows before their projections.
    rotations: Option<(MoeRotateVulkanKernel, MoeRotateVulkanKernel)>,
    up_gate: MoeUpGateVulkanKernel,
    down: MoeDownVulkanKernel,
}

impl MoeKernel for VkMoeKernel {
    type Backend = Vulkan;

    fn new(
        context: &VkContext,
        model_dim: u32,
        hidden_dim: u32,
        num_shared_experts: u32,
        num_routed_total_experts: u32,
        num_routed_active_experts: u32,
        has_shared_gate: bool,
        has_router_bias: bool,
        routing_mode: MoeRoutingMode,
        weight_scale: f32,
        activation: MoeExpertActivation,
        expert_format: MoeExpertFormat,
    ) -> Result<Self, Error> {
        assert!(model_dim.is_multiple_of(HADAMARD_TRANSFORM_BLOCK_SIZE));
        assert!(hidden_dim.is_multiple_of(HADAMARD_TRANSFORM_BLOCK_SIZE));
        assert!((1..=1024).contains(&num_routed_total_experts));
        assert!((1..=num_routed_total_experts).contains(&num_routed_active_experts));
        assert!(num_shared_experts + num_routed_active_experts <= 256);
        assert!(!has_shared_gate || num_shared_experts > 0);
        assert!(
            expert_format != MoeExpertFormat::TailBitingTrellis,
            "tail-biting trellis experts run on the Metal and CPU backends only"
        );
        let trellis = expert_format == MoeExpertFormat::MiraiS;
        assert!(!trellis || (model_dim.is_power_of_two() && hidden_dim.is_power_of_two() && model_dim <= 2048));
        Ok(Self {
            model_dim,
            hidden_dim,
            num_shared_experts,
            num_routed_total_experts,
            num_routed_active_experts,
            weight_scale,
            activation,
            logits: MoeRouterLogitsVulkanKernel::new(context, has_router_bias)?,
            select: MoeSelectExpertsVulkanKernel::new(context, routing_mode, has_shared_gate)?,
            rotations: trellis
                .then(|| {
                    Ok::<_, Error>((
                        MoeRotateVulkanKernel::new(context, DataType::BF16)?,
                        MoeRotateVulkanKernel::new(context, DataType::F32)?,
                    ))
                })
                .transpose()?,
            up_gate: MoeUpGateVulkanKernel::new(
                context,
                expert_format,
                activation.act_type,
                activation.gate_soft_cap.is_some(),
                activation.up_soft_cap.is_some(),
            )?,
            down: MoeDownVulkanKernel::new(context, expert_format)?,
        })
    }

    fn encode(
        &self,
        input: &ScratchBuffer,
        weights: MoeWeights<'_, Vulkan>,
        output: &mut ScratchBuffer,
        batch_dim: u32,
        command_buffer: &mut VkCommandBufferEncoding,
    ) -> Result<(), Error> {
        let model_dim = self.model_dim;
        let hidden_dim = self.hidden_dim;
        let num_shared = self.num_shared_experts;
        let num_routed = self.num_routed_total_experts;
        let num_active = num_shared + self.num_routed_active_experts;
        let command_buffer = &mut *command_buffer.debug_group("moe");

        let mut logits = command_buffer.allocate_scratch_for_shape(&[batch_dim, num_routed], DataType::F32)?;
        self.logits.encode(
            input,
            weights.router_weights,
            weights.router_bias,
            &mut logits,
            batch_dim,
            model_dim,
            num_routed,
            command_buffer,
        );
        let mut expert_ids = command_buffer.allocate_scratch_for_shape(&[batch_dim, num_active], DataType::U32)?;
        let mut expert_scores = command_buffer.allocate_scratch_for_shape(&[batch_dim, num_active], DataType::F32)?;
        self.select.encode(
            input,
            &logits,
            weights.expert_bias,
            weights.gate_weights,
            &mut expert_ids,
            &mut expert_scores,
            batch_dim,
            model_dim,
            num_shared,
            num_routed,
            self.num_routed_active_experts,
            self.weight_scale,
            command_buffer,
        );

        let rotated_input = if let Some((rotate_input, _)) = &self.rotations {
            let mut rotated = command_buffer.allocate_scratch_for_shape(&[batch_dim, model_dim], DataType::BF16)?;
            rotate_input.encode(
                input,
                weights.input_signs.expect("trellis input_signs"),
                &mut rotated,
                batch_dim,
                model_dim,
                command_buffer,
            );
            Some(rotated)
        } else {
            None
        };
        let hidden_rows = batch_dim * num_active;
        let mut hidden = command_buffer.allocate_scratch_for_shape(&[hidden_rows, hidden_dim], DataType::F32)?;
        let activation = self.activation;
        let (gate_min, gate_max) = activation.gate_clipping.unwrap_or((f32::NEG_INFINITY, f32::INFINITY));
        let (up_min, up_max) = activation.up_clipping.unwrap_or((f32::NEG_INFINITY, f32::INFINITY));
        self.up_gate.encode(
            rotated_input.as_ref().unwrap_or(input),
            &expert_ids,
            weights.routed_up_weights,
            weights.routed_up_scales,
            weights.routed_up_zero_points,
            weights.routed_up_global_scales,
            weights.shared_up_weights,
            weights.shared_up_scales,
            weights.shared_up_zero_points,
            weights.shared_up_global_scales,
            weights.up_output_signs,
            weights.down_input_signs,
            weights.codebooks,
            &mut hidden,
            batch_dim,
            model_dim,
            hidden_dim,
            num_shared,
            num_active,
            activation.alpha,
            gate_min,
            gate_max,
            up_min,
            up_max,
            activation.gate_soft_cap.unwrap_or_default(),
            activation.up_soft_cap.unwrap_or_default(),
            command_buffer,
        );
        let rotated_hidden = if let Some((_, rotate_hidden)) = &self.rotations {
            let mut rotated = command_buffer.allocate_scratch_for_shape(&[hidden_rows, hidden_dim], DataType::F32)?;
            rotate_hidden.encode(
                &hidden,
                weights.down_input_signs.expect("trellis down_input_signs"),
                &mut rotated,
                hidden_rows,
                hidden_dim,
                command_buffer,
            );
            Some(rotated)
        } else {
            None
        };
        self.down.encode(
            rotated_hidden.as_ref().unwrap_or(&hidden),
            &expert_ids,
            &expert_scores,
            weights.routed_down_weights,
            weights.routed_down_scales,
            weights.routed_down_zero_points,
            weights.routed_down_global_scales,
            weights.shared_down_weights,
            weights.shared_down_scales,
            weights.shared_down_zero_points,
            weights.shared_down_global_scales,
            weights.down_output_signs,
            weights.codebooks,
            output,
            batch_dim,
            model_dim,
            hidden_dim,
            num_shared,
            num_active,
            command_buffer,
        );
        Ok(())
    }
}
