mod mega;
mod staged;

use crate::{
    backends::{
        common::{
            Backend, BufferMut, CommandBufferEncoding, Context, CpuBuffer, GlobalBufferCpuGpu,
            gpu_types::{
                hadamard_order::HADAMARD_TRANSFORM_BLOCK_SIZE,
                moe::{MoeExpertFormat, MoeRoutingMode, MoeTailBitingExpert, MoeWeights},
            },
            kernel::{
                activation_transform::MAX_HADAMARD_BLOCK_SIZE,
                moe::{MoeExpertActivation, MoeExpertConfig, MoeKernel, MoeProjectionConfig, MoeTreeSet},
            },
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

const MEGA_MAX_BATCH: u32 = 32;

pub struct MetalMoeKernel {
    shape: MoeShape,
    tail_biting: Option<(GlobalGpuBuffer, GlobalGpuBuffer)>,
    mega: Option<MoeMega>,
    staged: MoeStaged,
}

type GlobalGpuBuffer = <Metal as Backend>::GlobalGpuBuffer;
type ScratchBuffer = <Metal as Backend>::ScratchBuffer;

fn build_tail_biting_table(
    context: &MetalContext,
    shared: &[MoeExpertConfig],
    routed: &[MoeExpertConfig],
    pick: fn(&MoeExpertConfig) -> MoeProjectionConfig,
    rows: u32,
    cols: u32,
) -> Result<GlobalGpuBuffer, MetalError> {
    let mut entries = Vec::with_capacity(shared.len() + routed.len());
    for group in [shared, routed] {
        let mut offset_words = 0u32;
        for expert in group {
            let MoeProjectionConfig::MiraiS(enc) = pick(expert) else {
                unreachable!("checked uniform MiraiS format");
            };
            entries.push(MoeTailBitingExpert {
                code_offset_words: offset_words,
                bits: enc.layout.coarse_bits | (enc.layout.fine_bits << 8),
                center: enc.params.center,
                code_scale: enc.params.code_scale,
            });
            offset_words += enc.layout.code_words(rows, cols);
        }
    }
    let mut buffer = context.create_buffer_cpu_gpu(size_of_val(entries.as_slice()))?;
    buffer.copyin(&entries);
    buffer.handoff()
}

fn build_tail_biting_tables(
    context: &MetalContext,
    shape: &MoeShape,
    shared_experts: &[MoeExpertConfig],
    routed_experts: &[MoeExpertConfig],
) -> Result<Option<(GlobalGpuBuffer, GlobalGpuBuffer)>, MetalError> {
    (shape.expert_format == MoeExpertFormat::MiraiS)
        .then(|| -> Result<_, MetalError> {
            Ok((
                build_tail_biting_table(
                    context,
                    shared_experts,
                    routed_experts,
                    |e| e.up,
                    2 * shape.hidden_dim,
                    shape.model_dim,
                )?,
                build_tail_biting_table(
                    context,
                    shared_experts,
                    routed_experts,
                    |e| e.down,
                    shape.model_dim,
                    shape.hidden_dim,
                )?,
            ))
        })
        .transpose()
}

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
    fn new(
        model_dim: u32,
        hidden_dim: u32,
        shared_experts: &[MoeExpertConfig],
        routed_experts: &[MoeExpertConfig],
        num_routed_active_experts: u32,
        has_shared_gate: bool,
        has_router_bias: bool,
        routing_mode: MoeRoutingMode,
        weight_scale: f32,
        activation: MoeExpertActivation,
    ) -> Result<Self, MetalError> {
        let expert_format = MoeExpertConfig::uniform_format(shared_experts, routed_experts)
            .ok_or_else(|| MetalError::CannotCreateFunction("Mixed expert formats are not supported".into()))?;
        let num_shared_experts = shared_experts.len() as u32;
        let num_routed_total_experts = routed_experts.len() as u32;
        let block_align = match expert_format {
            MoeExpertFormat::MiraiS => MAX_HADAMARD_BLOCK_SIZE,
            MoeExpertFormat::MiraiM | MoeExpertFormat::Nvfp4 => HADAMARD_TRANSFORM_BLOCK_SIZE,
        };
        assert!(num_routed_total_experts > 0);
        assert!(num_shared_experts + num_routed_total_experts > 1);
        assert!(model_dim.is_multiple_of(block_align));
        assert!(hidden_dim.is_multiple_of(block_align));
        assert!(num_shared_experts + num_routed_active_experts <= 256);
        assert!(!has_shared_gate || num_shared_experts > 0);
        Ok(Self {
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
        })
    }

    fn routing_shape(
        &self,
        batch: u32,
    ) -> [u32; 2] {
        assert!(batch <= 4096);
        [batch, self.num_active_experts()]
    }

    fn num_active_experts(&self) -> u32 {
        self.num_shared_experts + self.num_routed_active_experts
    }
}

impl MoeKernel<Metal> for MetalMoeKernel {
    fn new(
        context: &MetalContext,
        model_dim: u32,
        hidden_dim: u32,
        shared_experts: &[MoeExpertConfig],
        routed_experts: &[MoeExpertConfig],
        num_routed_active_experts: u32,
        has_shared_gate: bool,
        has_router_bias: bool,
        routing_mode: MoeRoutingMode,
        weight_scale: f32,
        activation: MoeExpertActivation,
    ) -> Result<Self, MetalError> {
        let shape = MoeShape::new(
            model_dim,
            hidden_dim,
            shared_experts,
            routed_experts,
            num_routed_active_experts,
            has_shared_gate,
            has_router_bias,
            routing_mode,
            weight_scale,
            activation,
        )?;
        let mega = context.supports_dynamic_caching.then(MoeMega::default);
        assert!(mega.is_none() || model_dim > 256);
        let tail_biting = build_tail_biting_tables(context, &shape, shared_experts, routed_experts)?;
        let staged = MoeStaged::new(context, &shape, mega.is_none())?;
        Ok(Self {
            shape,
            tail_biting,
            mega,
            staged,
        })
    }

    async fn prepare_weights(
        &self,
        router: &mut GlobalGpuBuffer,
        routed_up: &mut GlobalGpuBuffer,
        routed_down: &mut GlobalGpuBuffer,
        shared_up: Option<&mut GlobalGpuBuffer>,
        shared_down: Option<&mut GlobalGpuBuffer>,
        context: &MetalContext,
    ) -> Result<(), MetalError> {
        MoeMega::prepare_weights(&self.shape, router, routed_up, routed_down, shared_up, shared_down, context).await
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

    fn encode_tree_set(
        &self,
        input: &ScratchBuffer,
        weights: MoeWeights<'_, Metal>,
        output: &mut ScratchBuffer,
        batch_dim: u32,
        tree_set: Option<MoeTreeSet<'_, Metal>>,
        command_buffer: &mut MetalCommandBufferEncoding,
    ) -> Result<(), MetalError> {
        let mut expert_ids =
            command_buffer.allocate_scratch_for_shape(&self.shape.routing_shape(batch_dim), DataType::U32)?;
        self.encode_routed(input, weights, output, batch_dim, &mut expert_ids, tree_set, command_buffer)
    }
}

impl MoeShape {
    /// Whether the tree rule can run in the single-dispatch kernel for this batch: it routes the batch with the matrix
    /// router (more than 4 rows), keeps each row's values in registers (at most 16 rows), covers the experts with two
    /// per thread (at most 256), keeps each row's top-k in registers (k at most 8) and defines values by softmax.
    fn supports_tree_set(
        &self,
        batch_dim: u32,
    ) -> bool {
        (5..=16).contains(&batch_dim)
            && self.num_routed_total_experts <= 256
            && self.num_routed_active_experts <= 8
            && self.routing_mode == MoeRoutingMode::Softmax
    }
}

impl MetalMoeKernel {
    pub(crate) fn encode_inner(
        &self,
        input: &ScratchBuffer,
        weights: MoeWeights<'_, Metal>,
        output: &mut ScratchBuffer,
        batch_dim: u32,
        expert_ids: impl BufferMut<Metal>,
        command_buffer: &mut MetalCommandBufferEncoding,
    ) -> Result<(), MetalError> {
        self.encode_routed(input, weights, output, batch_dim, expert_ids, None, command_buffer)
    }

    pub(crate) fn encode_routed(
        &self,
        input: &ScratchBuffer,
        weights: MoeWeights<'_, Metal>,
        output: &mut ScratchBuffer,
        batch_dim: u32,
        expert_ids: impl BufferMut<Metal>,
        tree_set: Option<MoeTreeSet<'_, Metal>>,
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

        if let Some(mega) = &self.mega
            && batch_dim <= MEGA_MAX_BATCH
        {
            let tree_set = tree_set.filter(|_| self.shape.supports_tree_set(batch_dim));
            mega.encode(
                &self.shape,
                input,
                weights,
                self.tail_biting.as_ref(),
                output,
                batch_dim,
                intermediates,
                tree_set,
                command_buffer,
            )
        } else {
            self.staged.encode(
                &self.shape,
                input,
                weights,
                self.tail_biting.as_ref(),
                output,
                batch_dim,
                intermediates,
                command_buffer,
            )
        }
    }
}
