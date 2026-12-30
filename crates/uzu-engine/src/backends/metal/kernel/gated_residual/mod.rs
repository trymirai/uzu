use crate::{
    backends::{
        common::{
            Backend, BufferMut, BufferRef, CommandBufferEncoding, CommandBufferExecutable, CommandBufferPending,
            Context, CpuBuffer,
            gpu_types::gated_residual::{GatedResidualReadWeights, GatedResidualWeightsFormat},
            kernel::gated_residual::{GatedResidualPendingWrite, GatedResidualReadKernel},
        },
        metal::{
            Metal,
            command_buffer::MetalCommandBufferEncoding,
            context::MetalContext,
            error::MetalError,
            gpu_types::{
                gated_residual::{GatedResidualBatchTier, GatedResidualReadScratch},
                matmul::MetalMatmul,
            },
            kernel::{
                GatedResidualPrepareWeightsMetalKernel, GatedResidualReadDownMetalKernel,
                GatedResidualReadMegaMetalKernel, GatedResidualReadNormMetalKernel, GatedResidualReadReduceMetalKernel,
                GatedResidualReadUpMetalKernel,
            },
        },
    },
    data_type::DataType,
};

const MEGA_MAX_BATCH: u32 = 32;
const GROUP_SIZE: u32 = 64;
const NARROW_DOWN_TILES_PER_CORE: f32 = 2.0;
const LARGE_DOWN_TILES_PER_CORE: f32 = 2.5;

struct MegaPipelines {
    // Indexed by pending write, then by batch tier (8, 16 or 32 tokens).
    kernels: [[GatedResidualReadMegaMetalKernel; 3]; 2],
    down_splits: u32,
}

struct StagedPipelines {
    reduce: Option<GatedResidualReadReduceMetalKernel>,
    norm: [GatedResidualReadNormMetalKernel; 2],
    down_small: GatedResidualReadDownMetalKernel,
    down_large: Option<GatedResidualReadDownMetalKernel>,
    down_narrow: Option<GatedResidualReadDownMetalKernel>,
    up: GatedResidualReadUpMetalKernel,
}

pub struct MetalGatedResidualReadKernel {
    model_dim: u32,
    stream_count: u32,
    low_rank_dim: u32,
    has_write_gate: bool,
    weights_format: GatedResidualWeightsFormat,
    act_dtype: DataType,
    gpu_core_count: u32,
    mega: Option<MegaPipelines>,
    staged: StagedPipelines,
}

impl MetalGatedResidualReadKernel {
    fn down_kernel(
        &self,
        batch_dim: u32,
    ) -> &GatedResidualReadDownMetalKernel {
        let Some(large) = &self.staged.down_large else {
            return &self.staged.down_small;
        };
        let tiles_per_core = |tile_tokens: u32| {
            (batch_dim.div_ceil(tile_tokens) * (self.low_rank_dim / GROUP_SIZE)) as f32 / self.gpu_core_count as f32
        };
        match &self.staged.down_narrow {
            Some(_) if tiles_per_core(64) > LARGE_DOWN_TILES_PER_CORE => large,
            Some(narrow) if tiles_per_core(32) > NARROW_DOWN_TILES_PER_CORE => narrow,
            Some(_) => &self.staged.down_small,
            None if batch_dim > 512 => large,
            None => &self.staged.down_small,
        }
    }
}

impl GatedResidualReadKernel<Metal> for MetalGatedResidualReadKernel {
    fn new(
        context: &MetalContext,
        model_dim: u32,
        stream_count: u32,
        low_rank_dim: u32,
        norm_epsilon: f32,
        norm_scale_offset: f32,
        has_write_gate: bool,
        has_output_rht: bool,
        weights_format: GatedResidualWeightsFormat,
    ) -> Result<Self, MetalError> {
        assert!(
            model_dim > 0 && model_dim.is_multiple_of(GROUP_SIZE),
            "model_dim ({model_dim}) must be a positive multiple of {GROUP_SIZE}"
        );
        assert!(
            low_rank_dim > 0 && low_rank_dim.is_multiple_of(GROUP_SIZE),
            "low_rank_dim ({low_rank_dim}) must be a positive multiple of {GROUP_SIZE}"
        );
        assert!((1..=8).contains(&stream_count), "stream_count ({stream_count}) must be in 1..=8");

        let matmul = MetalMatmul::best_for(context);
        // Only use a persistent grid on devices with independent forward progress.
        let mega = if context.supports_dynamic_caching {
            // Keep the split count a power of two to balance the K ranges across SIMD groups.
            // Workers without a down block can handle normalization and write gates.
            let workers = 2 * context.gpu_core_count;
            let down_blocks = low_rank_dim / 32;
            let k_tiles = (model_dim * stream_count / (8 * GROUP_SIZE)).max(1);
            let down_splits = 1 << (workers / down_blocks).clamp(1, k_tiles).ilog2();
            let tiers = |has_pending_write| -> Result<_, MetalError> {
                let make_mega = |tier| {
                    GatedResidualReadMegaMetalKernel::new(
                        context,
                        matmul,
                        weights_format,
                        tier,
                        down_splits,
                        model_dim,
                        stream_count,
                        low_rank_dim,
                        norm_epsilon,
                        norm_scale_offset,
                        has_pending_write,
                        has_write_gate,
                        has_output_rht,
                        workers,
                    )
                };
                Ok([
                    make_mega(GatedResidualBatchTier::Le8)?,
                    make_mega(GatedResidualBatchTier::Le16)?,
                    make_mega(GatedResidualBatchTier::Le32)?,
                ])
            };
            Some(MegaPipelines {
                kernels: [tiers(false)?, tiers(true)?],
                down_splits,
            })
        } else {
            None
        };

        let packed_simd = mega.is_none()
            && weights_format == GatedResidualWeightsFormat::Int8H32
            && stream_count == 4
            && model_dim.is_multiple_of(1024);
        let (simdgroups, panels, act_dtype) = if packed_simd {
            (16, 1, DataType::F16)
        } else if matmul.is_mxu() && weights_format == GatedResidualWeightsFormat::Int8H32 {
            (4, 2, DataType::I8)
        } else {
            (4, 2, DataType::BF16)
        };
        let make_norm = |has_pending_write| {
            GatedResidualReadNormMetalKernel::new(
                context,
                matmul,
                weights_format,
                simdgroups,
                model_dim,
                stream_count,
                norm_epsilon,
                norm_scale_offset,
                has_pending_write,
                has_write_gate,
            )
        };
        let make_down = |panels, large_batch| {
            GatedResidualReadDownMetalKernel::new(
                context,
                matmul,
                weights_format,
                panels,
                model_dim,
                stream_count,
                low_rank_dim,
                large_batch,
            )
        };
        let staged = StagedPipelines {
            reduce: packed_simd
                .then(|| GatedResidualReadReduceMetalKernel::new(context, low_rank_dim, has_write_gate))
                .transpose()?,
            norm: [make_norm(false)?, make_norm(true)?],
            down_small: make_down(panels, false)?,
            down_large: (!packed_simd).then(|| make_down(2, true)).transpose()?,
            down_narrow: (matmul == MetalMatmul::Mxu16x16x16 && weights_format == GatedResidualWeightsFormat::Int8H32)
                .then(|| make_down(1, true))
                .transpose()?,
            up: GatedResidualReadUpMetalKernel::new(
                context,
                matmul,
                weights_format,
                simdgroups,
                model_dim,
                stream_count,
                low_rank_dim,
                norm_scale_offset,
                has_output_rht,
            )?,
        };

        Ok(Self {
            model_dim,
            stream_count,
            low_rank_dim,
            has_write_gate,
            weights_format,
            act_dtype,
            gpu_core_count: context.gpu_core_count,
            mega,
            staged,
        })
    }

    async fn prepare_weights(
        &self,
        down_weights: &mut <Metal as Backend>::GlobalGpuBuffer,
        up_weights: &mut <Metal as Backend>::GlobalGpuBuffer,
        context: &MetalContext,
    ) -> Result<(), MetalError> {
        if !context.supports_mxu && self.staged.reduce.is_none() {
            return Ok(());
        }
        let stream_dim = self.stream_count * self.model_dim;
        let prepare =
            GatedResidualPrepareWeightsMetalKernel::new(context, self.weights_format, self.staged.reduce.is_some())?;
        let mut packed_down = context.create_buffer_gpu(down_weights.size())?;
        let mut packed_up = context.create_buffer_gpu(up_weights.size())?;
        let mut cb = context.create_command_buffer(Some("prepare GatedResidual weights"), None)?;
        prepare.encode(&*down_weights, &mut packed_down, self.low_rank_dim, stream_dim, &mut cb);
        prepare.encode(&*up_weights, &mut packed_up, stream_dim, self.low_rank_dim, &mut cb);
        cb.end_encoding().submit().wait_until_completed().await?;
        *down_weights = packed_down;
        *up_weights = packed_up;
        Ok(())
    }

    fn encode(
        &self,
        mut stream: impl BufferMut<Metal>,
        pending_write: Option<GatedResidualPendingWrite<impl BufferRef<Metal>, impl BufferRef<Metal>>>,
        batch_dim: u32,
        weights: GatedResidualReadWeights<'_, Metal>,
        output: &mut <Metal as Backend>::ScratchBuffer,
        mut write_gates: Option<&mut <Metal as Backend>::ScratchBuffer>,
        command_buffer: &mut MetalCommandBufferEncoding,
    ) -> Result<(), MetalError> {
        let act_dtype = self.act_dtype;
        let use_w8a8 = act_dtype == DataType::I8;
        let is_int8 = self.weights_format == GatedResidualWeightsFormat::Int8H32;
        let stream_dim = self.stream_count * self.model_dim;
        let down_blocks = self.low_rank_dim / 32;
        let mega = self.mega.as_ref().filter(|_| batch_dim <= MEGA_MAX_BATCH);
        // Recompute normalization from one inverse RMS per stream on the staged INT8 MXU path.
        let mut xn = (!use_w8a8 || mega.is_some())
            .then(|| command_buffer.allocate_scratch_for_shape(&[batch_dim, stream_dim], DataType::BF16))
            .transpose()?;
        let mut xn_rot = is_int8
            .then(|| command_buffer.allocate_scratch_for_shape(&[batch_dim, stream_dim], act_dtype))
            .transpose()?;
        let mut xn_rot_scales = use_w8a8
            .then(|| command_buffer.allocate_scratch_for_shape(&[batch_dim, stream_dim / GROUP_SIZE], DataType::F32))
            .transpose()?;
        let mut hidden = command_buffer.allocate_scratch_for_shape(&[batch_dim, self.low_rank_dim], act_dtype)?;
        let mut hidden_scales = use_w8a8
            .then(|| command_buffer.allocate_scratch_for_shape(&[batch_dim, down_blocks], DataType::F32))
            .transpose()?;

        let pending = usize::from(pending_write.is_some());
        let (prev_write_gates, prev_update) = pending_write.map(|write| (write.write_gates, write.update)).unzip();
        let splits = if let Some(mega) = mega {
            mega.down_splits
        } else if self.staged.reduce.is_some() {
            // A packed stripe spans eight tokens and one H32 output block.
            let stripes = batch_dim.div_ceil(8) * down_blocks;
            (4 * self.gpu_core_count).div_ceil(stripes).next_power_of_two().min(16)
        } else {
            1
        };
        let mut partials = (splits > 1 || self.staged.reduce.is_some())
            .then(|| command_buffer.allocate_scratch_for_shape(&[down_blocks, batch_dim, splits, 32], DataType::F32))
            .transpose()?;

        if let Some(mega) = mega {
            // Normalization, hidden blocks, then one arrival counter per down block.
            let counter_slots = (2 + down_blocks) as usize;
            let mut counters = command_buffer.allocate_constant(counter_slots * 16 * size_of::<u32>())?;
            counters.as_slice_mut::<u32>().fill(0);

            let scratch = GatedResidualReadScratch {
                xn: xn.as_mut().unwrap(),
                xn_rot: xn_rot.as_mut(),
                xn_rot_scales: xn_rot_scales.as_mut(),
                hidden: &mut hidden,
                hidden_scales: hidden_scales.as_mut(),
                down_partials: partials.as_mut(),
            };

            let tier = match batch_dim {
                ..=8 => 0,
                9..=16 => 1,
                _ => 2,
            };
            mega.kernels[pending][tier].encode(
                stream,
                prev_write_gates,
                prev_update,
                output,
                write_gates,
                weights,
                scratch,
                &mut counters,
                batch_dim,
                command_buffer,
            );
            return Ok(());
        }

        // Packed normalization leaves one partial per input stream and output gate.
        let mut write_partials = (self.has_write_gate && self.staged.reduce.is_some())
            .then(|| {
                command_buffer
                    .allocate_scratch_for_shape(&[batch_dim, self.stream_count, self.stream_count], DataType::F32)
            })
            .transpose()?;
        let mut row_inv_rms = use_w8a8
            .then(|| command_buffer.allocate_scratch_for_shape(&[batch_dim, self.stream_count], DataType::F32))
            .transpose()?;
        self.staged.norm[pending].encode(
            stream.reborrow(),
            prev_write_gates,
            prev_update,
            weights,
            xn.as_mut(),
            xn_rot.as_mut(),
            xn_rot_scales.as_mut(),
            row_inv_rms.as_mut(),
            write_partials.as_mut().or(write_gates.as_deref_mut()),
            batch_dim,
            command_buffer,
        );
        let down_act = xn_rot.as_ref().or(xn.as_ref()).unwrap();
        self.down_kernel(batch_dim).encode(
            down_act,
            xn_rot_scales.as_ref(),
            weights,
            partials.as_mut().unwrap_or(&mut hidden),
            hidden_scales.as_mut(),
            batch_dim,
            splits,
            command_buffer,
        );
        if let (Some(reduce), Some(partials)) = (&self.staged.reduce, partials.as_ref()) {
            reduce.encode(
                partials,
                write_partials.as_ref(),
                weights,
                &mut hidden,
                write_gates,
                batch_dim,
                splits,
                command_buffer,
            );
        }
        self.staged.up.encode(
            &hidden,
            hidden_scales.as_ref(),
            xn.as_ref(),
            use_w8a8.then(|| stream.as_ref()),
            row_inv_rms.as_ref(),
            weights,
            output,
            batch_dim,
            command_buffer,
        );

        Ok(())
    }
}
