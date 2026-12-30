use crate::{
    backends::{
        common::{
            BufferMut, CommandBufferEncoding, CpuBuffer, gpu_types::moe::MoeExpertFormat,
            kernel::kernel_cache::KernelCache,
        },
        metal::{
            Metal,
            command_buffer::MetalCommandBufferEncoding,
            context::MetalContext,
            error::MetalError,
            gpu_types::{matmul::MetalMatmul, moe::MoeScratch},
            kernel::{
                MoeMegaMetalKernel,
                moe::{MoeDispatch, MoeShape},
            },
        },
    },
    data_type::DataType,
};

#[derive(Default)]
pub(super) struct MoeMega {
    kernels: KernelCache<(u32, bool), MoeMegaMetalKernel>,
}

impl MoeShape {
    /// The matrix router splits K into this many parts, so that a router of few tiles still occupies the cores.
    fn router_parts(
        &self,
        context: &MetalContext,
        batch_dim: u32,
        matmul: MetalMatmul,
    ) -> u32 {
        if batch_dim == 1 || (batch_dim <= 4 && matmul != MetalMatmul::Mxu8x16x16) {
            return 1;
        }
        let side = if matmul.is_mxu() {
            16
        } else {
            8
        };
        // One threadgroup projects four row tiles by up to two token panels.
        let tiles = self.num_routed_total_experts.div_ceil(4 * side) * batch_dim.div_ceil(2 * side);
        let blocks = self.model_dim.div_ceil(4 * side);
        let max_parts = (context.gpu_core_count / tiles).clamp(1, blocks);
        let blocks_per_part = blocks.div_ceil(max_parts);
        blocks.div_ceil(blocks_per_part)
    }
}

impl MoeMega {
    pub(super) fn encode(
        &self,
        dispatch: MoeDispatch<'_>,
        expert_ids: impl BufferMut<Metal>,
        command_buffer: &mut MetalCommandBufferEncoding,
    ) -> Result<(), MetalError> {
        let MoeDispatch {
            shape,
            input,
            weights,
            tail_biting,
            batch: batch_dim,
            trie,
            expert_scores,
            contributions,
        } = dispatch;
        let num_active_experts = shape.num_active_experts();
        let routed = shape.num_routed_total_experts as usize;
        let (matmul, router_parts) = {
            let context = command_buffer.context();
            let matmul = MetalMatmul::best_for(context);
            let router_parts = shape.router_parts(context, batch_dim, matmul);
            (matmul, router_parts)
        };
        let mxu = matmul.is_mxu();
        let has_tree_set = trie.is_some();

        // One count per expert followed by the number of nonempty experts.
        let count_words = (routed + 1).next_multiple_of(16);
        let prefetch_words = if has_tree_set {
            256
        } else {
            0
        };
        let mirai_s = shape.expert_format == MoeExpertFormat::MiraiS;
        let batch = batch_dim as usize;
        let active = num_active_experts as usize;
        // Router arrivals, four BatchSync cache lines, and per-chunk readiness.
        let arrivals = (batch + 4) * 16 + batch * active;
        let h128 = if mirai_s {
            batch * active * (shape.hidden_dim as usize / 128)
        } else {
            0
        };
        let mut counters =
            command_buffer.allocate_constant((count_words + prefetch_words + arrivals + h128) * size_of::<u32>())?;
        counters.as_slice_mut::<u32>().fill(0);

        let mut logits = command_buffer
            .allocate_scratch_for_shape(&[router_parts, batch_dim, shape.num_routed_total_experts], DataType::F32)?;
        let mut routes = command_buffer
            .allocate_scratch_for_shape(&[shape.num_routed_total_experts, batch_dim + 1], DataType::U32)?;
        let dtype = if mirai_s && mxu {
            DataType::I8
        } else {
            DataType::BF16
        };
        let mut activations = shape.activations(batch_dim, dtype, command_buffer)?;
        let mut rotated_input = mirai_s
            .then(|| command_buffer.allocate_scratch_for_shape(&[batch_dim, shape.model_dim], dtype))
            .transpose()?;
        let mut up_gate_tmp = mirai_s
            .then(|| {
                command_buffer
                    .allocate_scratch_for_shape(&[batch_dim, num_active_experts, 2 * shape.hidden_dim], DataType::BF16)
            })
            .transpose()?;

        let activation = shape.activation;
        let (gate_min, gate_max) = activation.gate_clipping.unwrap_or((f32::NEG_INFINITY, f32::INFINITY));
        let (up_min, up_max) = activation.up_clipping.unwrap_or((f32::NEG_INFINITY, f32::INFINITY));
        let kernel = self.kernels.get_or_try_insert((batch_dim, has_tree_set), || {
            MoeMegaMetalKernel::new(
                command_buffer.context(),
                matmul,
                batch_dim,
                shape.model_dim,
                shape.hidden_dim,
                shape.num_shared_experts,
                shape.num_routed_total_experts,
                shape.num_routed_active_experts,
                shape.has_shared_gate,
                shape.has_router_bias,
                shape.expert_format,
                shape.routing_mode,
                shape.weight_scale,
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
                router_parts,
                has_tree_set,
                shape.mass_floor.unwrap_or(1.0),
            )
        })?;
        let scratch = MoeScratch {
            logits: &mut logits,
            contributions,
            routes: &mut routes,
            expert_ids,
            expert_scores,
            hidden_output: &mut activations.hidden,
            rotated_input: rotated_input.as_mut(),
            input_scales: activations.input_scales.as_mut(),
            hidden_scales: activations.hidden_scales.as_mut(),
            up_gate_tmp: up_gate_tmp.as_mut(),
        };

        kernel.encode(
            input,
            weights,
            tail_biting.map(|(up, _)| up),
            tail_biting.map(|(_, down)| down),
            trie,
            scratch,
            &mut counters,
            command_buffer,
        );

        Ok(())
    }
}
