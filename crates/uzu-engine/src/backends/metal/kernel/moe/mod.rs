mod mega;
mod staged;

use crate::{
    backends::{
        common::{
            Backend, BufferMut, CommandBufferEncoding,
            gpu_types::{
                hadamard_order::HADAMARD_TRANSFORM_BLOCK_SIZE,
                moe::{MoeExpertFormat, MoeRoutingMode, MoeWeights},
            },
            kernel::moe::{MoeExpertActivation, MoeKernel},
        },
        metal::{
            Metal,
            command_buffer::MetalCommandBufferEncoding,
            context::MetalContext,
            error::MetalError,
            kernel::moe::{mega::MoeMega, staged::MoeStaged},
        },
    },
    data_type::DataType,
};

enum MoePipelines {
    Mega(MoeMega),
    Staged(MoeStaged),
}

pub struct MetalMoeKernel {
    shape: MoeShape,
    pipelines: MoePipelines,
}

type ScratchBuffer = <Metal as Backend>::ScratchBuffer;

struct MoeIntermediates<ExpertIds> {
    expert_ids: ExpertIds,
    expert_scores: ScratchBuffer,
    hidden_output: ScratchBuffer,
}

struct MoeShape {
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
}

impl MoeShape {
    fn routing_shape(
        &self,
        batch: u32,
    ) -> [u32; 2] {
        assert!(batch <= 1024);
        [batch, self.num_active_experts()]
    }

    fn num_active_experts(&self) -> u32 {
        self.num_shared_experts + self.num_routed_active_experts
    }
}

impl MoeKernel for MetalMoeKernel {
    type Backend = Metal;

    fn new(
        context: &MetalContext,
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
    ) -> Result<Self, MetalError> {
        assert!(model_dim > 256);
        assert!(num_routed_total_experts > 0);
        assert!(num_shared_experts + num_routed_total_experts > 1);
        assert!(model_dim.is_multiple_of(HADAMARD_TRANSFORM_BLOCK_SIZE));
        assert!(hidden_dim.is_multiple_of(HADAMARD_TRANSFORM_BLOCK_SIZE));
        assert!(num_shared_experts + num_routed_active_experts <= 256);
        assert!(!has_shared_gate || num_shared_experts > 0);
        // The trellis tiles decode 64-column groups; the Kronecker rotations are H_(K/32) x H_32 (K <= 2048) and
        // H_(H/32) x H_32 (H <= 512).
        let trellis = expert_format == MoeExpertFormat::Trellis;
        assert!(
            !trellis
                || (model_dim.is_power_of_two()
                    && hidden_dim.is_power_of_two()
                    && (64..=2048).contains(&model_dim)
                    && (64..=512).contains(&hidden_dim))
        );
        let shape = MoeShape {
            model_dim,
            hidden_dim,
            num_shared_experts,
            num_routed_total_experts,
            num_routed_active_experts,
            has_shared_gate,
            has_router_bias,
            routing_mode,
            weight_scale,
            activation,
            expert_format,
        };
        let use_mega = match std::env::var_os("UZU_MOE") {
            None => context.supports_dynamic_caching, // Apple9 and later
            Some(mode) if mode == "mega" => true,
            Some(mode) if mode == "staged" => false,
            Some(mode) => return Err(MetalError::InvalidMoeImplementation(mode)),
        } || trellis; // Only the mega kernel decodes trellis experts.
        let pipelines = if use_mega {
            MoePipelines::Mega(MoeMega::default())
        } else {
            MoePipelines::Staged(MoeStaged::new(context, &shape)?)
        };
        Ok(Self {
            shape,
            pipelines,
        })
    }

    async fn prepare_weights(
        &self,
        router: &mut <Metal as Backend>::GlobalGpuBuffer,
        routed_up: &mut <Metal as Backend>::GlobalGpuBuffer,
        routed_down: &mut <Metal as Backend>::GlobalGpuBuffer,
        shared_up: Option<&mut <Metal as Backend>::GlobalGpuBuffer>,
        shared_down: Option<&mut <Metal as Backend>::GlobalGpuBuffer>,
        context: &MetalContext,
    ) -> Result<(), MetalError> {
        match &self.pipelines {
            MoePipelines::Mega(_) => {
                MoeMega::prepare_weights(&self.shape, router, routed_up, routed_down, shared_up, shared_down, context)
                    .await
            },
            MoePipelines::Staged(_) => Ok(()),
        }
    }

    fn encode(
        &self,
        input: &ScratchBuffer,
        weights: MoeWeights<'_, Metal>,
        output: &mut ScratchBuffer,
        batch_dim: u32,
        command_buffer: &mut MetalCommandBufferEncoding,
    ) -> Result<(), MetalError> {
        let mut expert_ids =
            command_buffer.allocate_scratch_for_shape(&self.shape.routing_shape(batch_dim), DataType::U32)?;
        self.encode_inner(input, weights, output, batch_dim, &mut expert_ids, command_buffer)
    }
}

impl MetalMoeKernel {
    pub(crate) fn encode_inner(
        &self,
        input: &ScratchBuffer,
        weights: MoeWeights<'_, Metal>,
        output: &mut ScratchBuffer,
        batch_dim: u32,
        expert_ids: impl BufferMut<Backend = Metal>,
        command_buffer: &mut MetalCommandBufferEncoding,
    ) -> Result<(), MetalError> {
        let routing_shape @ [_, num_active_experts] = self.shape.routing_shape(batch_dim);
        assert!(expert_ids.size() >= batch_dim as usize * num_active_experts as usize * size_of::<u32>());
        let intermediates = MoeIntermediates {
            expert_ids,
            expert_scores: command_buffer.allocate_scratch_for_shape(&routing_shape, DataType::F32)?,
            hidden_output: command_buffer
                .allocate_scratch_for_shape(&[batch_dim, num_active_experts, self.shape.hidden_dim], DataType::BF16)?,
        };

        match &self.pipelines {
            MoePipelines::Mega(mega) => {
                mega.encode(&self.shape, input, weights, output, batch_dim, intermediates, command_buffer)
            },
            MoePipelines::Staged(staged) => {
                staged.encode(&self.shape, input, weights, output, batch_dim, intermediates, command_buffer)
            },
        }
    }
}
