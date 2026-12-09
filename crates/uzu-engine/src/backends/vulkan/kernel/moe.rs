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
            gpu_types::constants::MOE_GROUP_TOKENS,
            kernel::{
                MoeDownGroupedVulkanKernel, MoeDownVulkanKernel, MoeGroupExpertsVulkanKernel, MoeOutputVulkanKernel,
                MoeRotateVulkanKernel, MoeRouterLogitsVulkanKernel, MoeSelectExpertsVulkanKernel,
                MoeUpGateGroupedVulkanKernel, MoeUpGateVulkanKernel,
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
    grouped: Grouped,
}

// Large batches route each (token, slot) row to its expert's list, so each expert's weights are read once per chunk of
// rows instead of once per row.
struct Grouped {
    group: MoeGroupExpertsVulkanKernel,
    up_gate: MoeUpGateGroupedVulkanKernel,
    down: MoeDownGroupedVulkanKernel,
    output: MoeOutputVulkanKernel,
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
        let gate_soft_cap = activation.gate_soft_cap.is_some();
        let up_soft_cap = activation.up_soft_cap.is_some();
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
                gate_soft_cap,
                up_soft_cap,
            )?,
            down: MoeDownVulkanKernel::new(context, expert_format)?,
            grouped: Grouped {
                group: MoeGroupExpertsVulkanKernel::new(context)?,
                up_gate: MoeUpGateGroupedVulkanKernel::new(
                    context,
                    expert_format,
                    activation.act_type,
                    gate_soft_cap,
                    up_soft_cap,
                )?,
                down: MoeDownGroupedVulkanKernel::new(context, expert_format)?,
                output: MoeOutputVulkanKernel::new(context, expert_format)?,
            },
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
        let top_k = self.num_routed_active_experts;
        let num_active = num_shared + top_k;
        // Grouped work is faster from about a quarter as many rows as experts (4090, 257 experts with 9 active).
        let grouped = batch_dim > 1 && 4 * batch_dim * num_active >= num_shared + num_routed;
        // Router logits, then the up, gate and down projections of every active expert row.
        command_buffer.declare_work(
            2 * u64::from(batch_dim)
                * u64::from(model_dim)
                * (u64::from(num_routed) + 3 * u64::from(num_active) * u64::from(hidden_dim)),
        );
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
            top_k,
            self.weight_scale,
            command_buffer,
        );
        let routes = if grouped {
            let mut routes =
                command_buffer.allocate_scratch_for_shape(&[num_shared + num_routed, batch_dim], DataType::U32)?;
            // An expert with r rows takes ceil(r / MOE_GROUP_TOKENS) chunks; the routed rows maximize that by filling
            // as many experts as possible.
            let routed_rows = batch_dim * top_k;
            let nonempty = num_routed.min(routed_rows);
            let max_chunks = num_shared * batch_dim.div_ceil(MOE_GROUP_TOKENS)
                + nonempty
                + (routed_rows - nonempty) / MOE_GROUP_TOKENS;
            let mut chunks = command_buffer.allocate_scratch_for_shape(&[max_chunks, 3], DataType::U32)?;
            let mut chunk_count = command_buffer.allocate_scratch_for_shape(&[1], DataType::U32)?;
            self.grouped.group.encode(
                &expert_ids,
                &mut routes,
                &mut chunks,
                &mut chunk_count,
                batch_dim,
                num_shared,
                num_routed,
                top_k,
                command_buffer,
            );
            Some((routes, chunks, chunk_count, max_chunks))
        } else {
            None
        };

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
        let expert_input = rotated_input.as_ref().unwrap_or(input);
        let hidden_rows = batch_dim * num_active;
        let mut hidden = command_buffer.allocate_scratch_for_shape(&[hidden_rows, hidden_dim], DataType::F32)?;
        let activation = self.activation;
        let (gate_min, gate_max) = activation.gate_clipping.unwrap_or((f32::NEG_INFINITY, f32::INFINITY));
        let (up_min, up_max) = activation.up_clipping.unwrap_or((f32::NEG_INFINITY, f32::INFINITY));
        let gate_soft_cap = activation.gate_soft_cap.unwrap_or_default();
        let up_soft_cap = activation.up_soft_cap.unwrap_or_default();
        if let Some((routes, chunks, chunk_count, max_chunks)) = &routes {
            self.grouped.up_gate.encode(
                expert_input,
                routes,
                chunks,
                chunk_count,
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
                *max_chunks,
                model_dim,
                hidden_dim,
                num_shared,
                num_active,
                activation.alpha,
                gate_min,
                gate_max,
                up_min,
                up_max,
                gate_soft_cap,
                up_soft_cap,
                command_buffer,
            );
        } else {
            self.up_gate.encode(
                expert_input,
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
                gate_soft_cap,
                up_soft_cap,
                command_buffer,
            );
        }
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
        let expert_hidden = rotated_hidden.as_ref().unwrap_or(&hidden);
        if let Some((routes, chunks, chunk_count, max_chunks)) = &routes {
            let mut accumulators = command_buffer.allocate_scratch_for_shape(&[batch_dim, model_dim], DataType::F32)?;
            command_buffer.encode_fill(&mut accumulators, 0);
            self.grouped.down.encode(
                expert_hidden,
                routes,
                chunks,
                chunk_count,
                &expert_scores,
                weights.routed_down_weights,
                weights.routed_down_scales,
                weights.routed_down_zero_points,
                weights.routed_down_global_scales,
                weights.shared_down_weights,
                weights.shared_down_scales,
                weights.shared_down_zero_points,
                weights.shared_down_global_scales,
                weights.codebooks,
                &mut accumulators,
                *max_chunks,
                model_dim,
                hidden_dim,
                num_shared,
                num_active,
                command_buffer,
            );
            self.grouped.output.encode(
                &accumulators,
                weights.down_output_signs,
                output,
                batch_dim,
                model_dim,
                command_buffer,
            );
        } else {
            self.down.encode(
                expert_hidden,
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
        }
        Ok(())
    }
}
