mod mega;
mod staged;

use crate::{
    backends::{
        common::{
            Backend, BufferMut, CommandBufferEncoding, CommandBufferExecutable, CommandBufferPending, Context,
            CpuBuffer, GlobalBufferCpuGpu,
            gpu_types::{
                hadamard_order::HADAMARD_TRANSFORM_BLOCK_SIZE,
                moe::{MoeExpertFormat, MoeRoutingMode, MoeTailBitingExpert, MoeWeights},
            },
            kernel::{
                activation_transform::MAX_HADAMARD_BLOCK_SIZE,
                moe::{MoeExpertActivation, MoeExpertConfig, MoeKernel, MoeProjectionConfig},
            },
        },
        metal::{
            Metal,
            command_buffer::MetalCommandBufferEncoding,
            context::MetalContext,
            error::MetalError,
            kernel::{
                MoeOutputMetalKernel, MoePrepareExpertsMetalKernel, MoePrepareRouterMetalKernel,
                moe::{mega::MoeMega, staged::MoeStaged},
            },
        },
    },
    data_type::DataType,
};

const MEGA_MAX_BATCH: u32 = 32;
const MEGA_TREE_SET_MAX_BATCH: u32 = 16;

pub struct MetalMoeKernel {
    shape: MoeShape,
    tail_biting: Option<(GlobalGpuBuffer, GlobalGpuBuffer)>,
    mega: Option<MoeMega>,
    staged: MoeStaged,
    finish: MoeOutputMetalKernel,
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

struct MoeDispatch<'a> {
    shape: &'a MoeShape,
    input: &'a ScratchBuffer,
    weights: MoeWeights<'a, Metal>,
    tail_biting: Option<&'a (GlobalGpuBuffer, GlobalGpuBuffer)>,
    batch: u32,
    trie: Option<&'a GlobalGpuBuffer>,
    expert_scores: &'a mut ScratchBuffer,
    contributions: &'a mut ScratchBuffer,
}

struct ExpertActivations {
    hidden: ScratchBuffer,
    input_scales: Option<ScratchBuffer>,
    hidden_scales: Option<ScratchBuffer>,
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
    mass_floor: Option<f32>,
    expert_format: MoeExpertFormat,
}

impl MoeShape {
    fn activations(
        &self,
        batch: u32,
        dtype: DataType,
        cb: &mut MetalCommandBufferEncoding,
    ) -> Result<ExpertActivations, MetalError> {
        let active = self.num_active_experts();
        let hidden = cb.allocate_scratch_for_shape(&[batch, active, self.hidden_dim], dtype)?;
        // A quantized activation group carries a scale and the negated sum of its integers.
        let (input_scales, hidden_scales) = if dtype == DataType::I8 {
            let group = if self.expert_format == MoeExpertFormat::MiraiS {
                128
            } else {
                64
            };
            let input = cb.allocate_scratch_for_shape(&[batch, self.model_dim / group, 2], DataType::F32)?;
            let hidden = cb.allocate_scratch_for_shape(&[batch, active, self.hidden_dim / group, 2], DataType::F32)?;
            (Some(input), Some(hidden))
        } else {
            (None, None)
        };
        Ok(ExpertActivations {
            hidden,
            input_scales,
            hidden_scales,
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
        mass_floor: Option<f32>,
    ) -> Result<Self, MetalError> {
        let expert_format = MoeExpertConfig::uniform_format(shared_experts, routed_experts)
            .ok_or_else(|| MetalError::CannotCreateFunction("Mixed expert formats are not supported".into()))?;
        let num_shared_experts = shared_experts.len() as u32;
        let num_routed_total_experts = routed_experts.len() as u32;
        // Each routed expert has room for at most one pair per token.
        if !(1..=num_routed_total_experts).contains(&num_routed_active_experts) {
            return Err(MetalError::CannotCreateFunction(format!(
                "Invalid MoE top_k={num_routed_active_experts} for {num_routed_total_experts} routed experts"
            )));
        }
        if mass_floor.is_some()
            && (routing_mode != MoeRoutingMode::Softmax
                || num_routed_total_experts > 256
                || num_routed_active_experts > 8)
        {
            return Err(MetalError::CannotCreateFunction(format!(
                "MoE mass_floor requires Softmax routing with <= 256 routed experts and <= 8 active experts \
                 (got mode={routing_mode:?}, routed={num_routed_total_experts}, active={num_routed_active_experts})"
            )));
        }
        let block_align = match expert_format {
            MoeExpertFormat::MiraiS => MAX_HADAMARD_BLOCK_SIZE,
            MoeExpertFormat::MiraiM | MoeExpertFormat::Nvfp4 => HADAMARD_TRANSFORM_BLOCK_SIZE,
        };
        assert!(num_shared_experts + num_routed_total_experts > 1);
        assert!(model_dim.is_multiple_of(block_align));
        assert!(hidden_dim.is_multiple_of(block_align));
        assert!(num_shared_experts + num_routed_active_experts <= 256);
        assert!(!has_shared_gate || num_shared_experts > 0);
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
            mass_floor,
            expert_format,
        };
        let mega = context.supports_dynamic_caching.then(MoeMega::default);
        assert!(mega.is_none() || model_dim > 256);
        let tail_biting = if expert_format == MoeExpertFormat::MiraiS {
            let table =
                |pick, rows, cols| build_tail_biting_table(context, shared_experts, routed_experts, pick, rows, cols);
            Some((table(|e| e.up, 2 * hidden_dim, model_dim)?, table(|e| e.down, model_dim, hidden_dim)?))
        } else {
            None
        };
        let staged = MoeStaged::new(context, &shape, mega.is_none())?;
        Ok(Self {
            shape,
            tail_biting,
            mega,
            staged,
            finish: MoeOutputMetalKernel::new(
                context,
                model_dim,
                expert_format,
                num_shared_experts + num_routed_active_experts,
                mass_floor.is_some(),
            )?,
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
        let shape = &self.shape;
        let mut cb = context.create_command_buffer(Some("prepare MoE weights"), None)?;
        let mut packed_router = context.create_buffer_gpu(router.size())?;
        MoePrepareRouterMetalKernel::new(context)?.encode(
            &*router,
            &mut packed_router,
            shape.model_dim,
            shape.num_routed_total_experts,
            &mut cb,
        );
        let simd8 = self.staged.packed_simd8;
        let mut packed = Vec::new();
        if simd8 || (context.supports_mxu && shape.expert_format != MoeExpertFormat::MiraiS) {
            let prepare =
                MoePrepareExpertsMetalKernel::new(context, shape.expert_format == MoeExpertFormat::MiraiM, simd8)?;
            let groups = [
                (Some((routed_up, routed_down)), shape.num_routed_total_experts),
                (shared_up.zip(shared_down), shape.num_shared_experts),
            ];
            for (buffers, count) in groups {
                let Some((up, down)) = buffers else {
                    continue;
                };
                for (src, input, output) in
                    [(up, shape.model_dim, 2 * shape.hidden_dim), (down, shape.hidden_dim, shape.model_dim)]
                {
                    let mut dst = context.create_buffer_gpu(src.size())?;
                    prepare.encode(&*src, &mut dst, input, output, count, &mut cb);
                    packed.push((src, dst));
                }
            }
        }
        cb.end_encoding().submit().wait_until_completed().await?;
        *router = packed_router;
        for (src, dst) in packed {
            *src = dst;
        }
        Ok(())
    }

    fn encode(
        &self,
        input: &ScratchBuffer,
        weights: MoeWeights<'_, Metal>,
        output: &mut ScratchBuffer,
        batch_dim: u32,
        trie: Option<&GlobalGpuBuffer>,
        command_buffer: &mut MetalCommandBufferEncoding,
    ) -> Result<(), MetalError> {
        let mut expert_ids =
            command_buffer.allocate_scratch_for_shape(&self.shape.routing_shape(batch_dim), DataType::U32)?;
        self.encode_inner(input, weights, output, batch_dim, trie, &mut expert_ids, command_buffer)
    }
}

impl MetalMoeKernel {
    pub(crate) fn encode_inner(
        &self,
        input: &ScratchBuffer,
        weights: MoeWeights<'_, Metal>,
        output: &mut ScratchBuffer,
        batch_dim: u32,
        trie: Option<&GlobalGpuBuffer>,
        expert_ids: impl BufferMut<Metal>,
        command_buffer: &mut MetalCommandBufferEncoding,
    ) -> Result<(), MetalError> {
        let routing_shape @ [_, num_active_experts] = self.shape.routing_shape(batch_dim);
        assert!(expert_ids.size() >= batch_dim as usize * num_active_experts as usize * size_of::<u32>());
        let trie = trie.filter(|_| self.shape.mass_floor.is_some());
        let mut expert_scores = command_buffer.allocate_scratch_for_shape(&routing_shape, DataType::F32)?;
        let mut contributions = command_buffer
            .allocate_scratch_for_shape(&[batch_dim, num_active_experts, self.shape.model_dim], DataType::BF16)?;
        let dispatch = MoeDispatch {
            shape: &self.shape,
            input,
            weights,
            tail_biting: self.tail_biting.as_ref(),
            batch: batch_dim,
            trie,
            expert_scores: &mut expert_scores,
            contributions: &mut contributions,
        };

        let mega_max_batch = if trie.is_some() {
            MEGA_TREE_SET_MAX_BATCH
        } else {
            MEGA_MAX_BATCH
        };
        if let Some(mega) = &self.mega
            && batch_dim <= mega_max_batch
        {
            mega.encode(dispatch, expert_ids, command_buffer)
        } else {
            self.staged.encode(dispatch, expert_ids, command_buffer)
        }?;
        let signs = weights.down_output_signs.filter(|_| self.shape.expert_format == MoeExpertFormat::MiraiM);
        self.finish.encode(&contributions, &expert_scores, signs, output, batch_dim, command_buffer);
        Ok(())
    }
}
