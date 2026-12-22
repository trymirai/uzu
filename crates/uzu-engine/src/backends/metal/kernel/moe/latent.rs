use crate::{
    backends::{
        common::{
            Buffer, CommandBufferEncoding, CommandBufferExecutable, CommandBufferPending, Context, CpuBuffer,
            GlobalBufferCpuGpu,
            gpu_types::moe::{MoeExpertFormat, MoeRoutingMode, MoeTailBitingExpert, MoeWeights},
            kernel::{
                latent_moe::{LatentMoeKernel, LatentMoeShape},
                matmul::TailBitingEncoding,
            },
        },
        metal::{
            Metal,
            command_buffer::MetalCommandBufferEncoding,
            context::MetalContext,
            error::MetalError,
            gpu_types::matmul::MetalMatmul,
            kernel::{
                LatentMoeDownMetalKernel, LatentMoeHiddenMixMetalKernel, LatentMoePrepareInputMetalKernel,
                LatentMoeUpMetalKernel, MoeGroupExpertsMetalKernel, MoeOutputMetalKernel, MoePrepareRouterMetalKernel,
                MoeRouterLogitsMetalKernel, MoeSelectExpertsMetalKernel,
                moe::{GlobalGpuBuffer, ScratchBuffer},
            },
        },
    },
    data_type::DataType,
};

const HIDDEN_DIM: u32 = <MetalLatentMoeKernel as LatentMoeKernel<Metal>>::HIDDEN_DIM;
/// Three cache lines: chunk count, up queue, down queue. Per-expert token counts follow.
const SYNC_WORDS: u32 = 3 * 16;

/// One way to run the experts: `grouped` batches the tokens of an expert, otherwise every (token, expert) is separate.
struct Experts {
    int8: bool,
    select: MoeSelectExpertsMetalKernel,
    prepare_input: LatentMoePrepareInputMetalKernel,
    up: LatentMoeUpMetalKernel,
    mix: LatentMoeHiddenMixMetalKernel,
    down: LatentMoeDownMetalKernel,
}

impl Experts {
    fn new(
        context: &MetalContext,
        shape: LatentMoeShape,
        grouped: bool,
    ) -> Result<Self, MetalError> {
        let matmul = MetalMatmul::best_for(context);
        let int8 = grouped && matmul.is_mxu();
        let (latent, active) = (shape.latent_dim, shape.num_active_experts);
        Ok(Self {
            int8,
            select: MoeSelectExpertsMetalKernel::new(
                context,
                shape.model_dim,
                0,
                shape.num_experts,
                active,
                false,
                MoeRoutingMode::SigmoidBiasGating,
                shape.weight_scale,
                grouped,
            )?,
            prepare_input: LatentMoePrepareInputMetalKernel::new(context, latent, int8)?,
            up: LatentMoeUpMetalKernel::new(
                context,
                matmul,
                latent,
                active,
                int8,
                grouped,
                shape.activation,
                shape.activation_alpha,
            )?,
            mix: LatentMoeHiddenMixMetalKernel::new(context, int8)?,
            down: LatentMoeDownMetalKernel::new(context, matmul, latent, active, int8, grouped)?,
        })
    }
}

pub struct MetalLatentMoeKernel {
    shape: LatentMoeShape,
    chunk_size: u32,
    up_experts: GlobalGpuBuffer,
    down_experts: GlobalGpuBuffer,
    logits: MoeRouterLogitsMetalKernel,
    group: MoeGroupExpertsMetalKernel,
    direct: Experts,
    grouped: Experts,
    finish: MoeOutputMetalKernel,
}

fn expert_table(
    context: &MetalContext,
    encodings: &[TailBitingEncoding],
    rows: u32,
    cols: u32,
) -> Result<GlobalGpuBuffer, MetalError> {
    let mut code_offset_words = 0;
    let entries: Vec<_> = encodings
        .iter()
        .map(|encoding| {
            let entry = MoeTailBitingExpert {
                code_offset_words,
                bits: encoding.layout.coarse_bits | (encoding.layout.fine_bits << 8),
                center: encoding.params.center,
                code_scale: encoding.params.code_scale,
            };
            code_offset_words += encoding.layout.code_words(rows, cols);
            entry
        })
        .collect();
    let mut buffer = context.create_buffer_cpu_gpu(size_of_val(entries.as_slice()))?;
    buffer.copyin(&entries);
    buffer.handoff()
}

impl LatentMoeKernel<Metal> for MetalLatentMoeKernel {
    fn new(
        context: &MetalContext,
        shape: LatentMoeShape,
        up_encodings: &[TailBitingEncoding],
        down_encodings: &[TailBitingEncoding],
    ) -> Result<Self, MetalError> {
        assert!(shape.latent_dim.is_multiple_of(256) && shape.num_active_experts <= 32);
        let matmul = MetalMatmul::best_for(context);
        let chunk_size = if matmul.is_mxu() {
            32
        } else {
            16
        };
        Ok(Self {
            shape,
            chunk_size,
            up_experts: expert_table(context, up_encodings, HIDDEN_DIM, shape.latent_dim)?,
            down_experts: expert_table(context, down_encodings, shape.latent_dim, HIDDEN_DIM)?,
            logits: MoeRouterLogitsMetalKernel::new(context, matmul, shape.model_dim, shape.num_experts, false)?,
            group: MoeGroupExpertsMetalKernel::new(context, 0, shape.num_experts, chunk_size)?,
            direct: Experts::new(context, shape, false)?,
            grouped: Experts::new(context, shape, true)?,
            finish: MoeOutputMetalKernel::new(context, shape.latent_dim, MoeExpertFormat::MiraiS)?,
        })
    }

    async fn prepare_router(
        &self,
        router: GlobalGpuBuffer,
        context: &MetalContext,
    ) -> Result<GlobalGpuBuffer, MetalError> {
        let mut cb = context.create_command_buffer(Some("prepare latent MoE router"), None)?;
        let mut packed = context.create_buffer_gpu(router.size())?;
        MoePrepareRouterMetalKernel::new(context)?.encode(
            &router,
            &mut packed,
            self.shape.model_dim,
            self.shape.num_experts,
            &mut cb,
        );
        cb.end_encoding().submit().wait_until_completed().await?;
        Ok(packed)
    }

    fn encode(
        &self,
        shortcut: &ScratchBuffer,
        latent: &ScratchBuffer,
        weights: MoeWeights<'_, Metal>,
        batch: u32,
        cb: &mut MetalCommandBufferEncoding,
    ) -> Result<ScratchBuffer, MetalError> {
        let LatentMoeShape {
            latent_dim,
            num_experts,
            num_active_experts: active,
            ..
        } = self.shape;
        let grouped = batch * active >= 2 * num_experts;
        let experts = if grouped {
            &self.grouped
        } else {
            &self.direct
        };

        let mut logits = cb.allocate_scratch_for_shape(&[batch, num_experts], DataType::F32)?;
        self.logits.encode(shortcut, weights.router_weights, None::<&ScratchBuffer>, &mut logits, batch, cb);

        let mut sync = cb.allocate_constant((SYNC_WORDS + num_experts) as usize * size_of::<u32>())?;
        sync.as_slice_mut::<u32>().fill(0);
        let mut expert_ids = cb.allocate_scratch_for_shape(&[batch, active], DataType::U32)?;
        let mut expert_scores = cb.allocate_scratch_for_shape(&[batch, active], DataType::F32)?;
        let mut routes =
            grouped.then(|| cb.allocate_scratch_for_shape(&[num_experts, batch], DataType::U32)).transpose()?;
        experts.select.encode(
            shortcut,
            weights,
            &mut logits,
            &mut expert_ids,
            &mut expert_scores,
            routes.as_mut(),
            grouped.then_some(&mut sync),
            batch,
            cb,
        );
        let chunks = if grouped {
            let pairs = batch * active;
            let nonempty = num_experts.min(pairs);
            let mut chunks = cb.allocate_scratch_for_shape(&[nonempty + pairs / self.chunk_size, 3], DataType::U32)?;
            self.group.encode(&mut chunks, &mut sync, batch, cb);
            Some(chunks)
        } else {
            None
        };
        let routes = routes.as_ref().unwrap_or(&expert_ids);

        let value_type = if experts.int8 {
            DataType::I8
        } else {
            DataType::BF16
        };
        let mut input = cb.allocate_scratch_for_shape(&[batch, latent_dim], value_type)?;
        let mut input_scales = experts
            .int8
            .then(|| cb.allocate_scratch_for_shape(&[batch, latent_dim / 128, 2], DataType::F32))
            .transpose()?;
        experts.prepare_input.encode(
            latent,
            weights.up_input_signs.expect("experts are rotated"),
            &mut input,
            input_scales.as_mut(),
            batch,
            cb,
        );

        let mut hidden = cb.allocate_scratch_for_shape(&[batch, active, HIDDEN_DIM], DataType::F16)?;
        experts.up.encode(
            &input,
            input_scales.as_ref(),
            weights,
            &self.up_experts,
            routes,
            chunks.as_ref(),
            &mut sync,
            &mut hidden,
            batch,
            cb,
        );
        let mut mixed = cb.allocate_scratch_for_shape(&[batch, active, HIDDEN_DIM], value_type)?;
        let mut hidden_scales = experts
            .int8
            .then(|| cb.allocate_scratch_for_shape(&[batch, active, HIDDEN_DIM / 128, 2], DataType::F32))
            .transpose()?;
        experts.mix.encode(&hidden, &mut mixed, hidden_scales.as_mut(), batch * active, cb);

        let rows_per_token = if grouped {
            1
        } else {
            active
        };
        let mut accum = cb.allocate_scratch_for_shape(&[batch, rows_per_token, latent_dim], DataType::F32)?;
        if grouped {
            cb.encode_fill(&mut accum, 0);
        }
        experts.down.encode(
            &mixed,
            hidden_scales.as_ref(),
            weights,
            &self.down_experts,
            routes,
            chunks.as_ref(),
            &mut sync,
            &expert_scores,
            &mut accum,
            batch,
            cb,
        );
        let mut output = cb.allocate_scratch_for_shape(&[batch, latent_dim], DataType::BF16)?;
        self.finish.encode(&accum, weights, &mut output, batch, rows_per_token, cb);
        Ok(output)
    }
}
