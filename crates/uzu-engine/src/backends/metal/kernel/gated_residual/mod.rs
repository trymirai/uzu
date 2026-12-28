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
                GatedResidualReadMegaMetalKernel, GatedResidualReadNormMetalKernel, GatedResidualReadUpMetalKernel,
            },
        },
    },
    data_type::DataType,
};

const MEGA_MAX_BATCH: u32 = 32;
const GROUP_SIZE: u32 = 64;
const NARROW_DOWN_TILES_PER_CORE: f32 = 2.0;
const LARGE_DOWN_TILES_PER_CORE: f32 = 2.5;

struct MegaTierPipelines {
    le8: GatedResidualReadMegaMetalKernel,
    le16: GatedResidualReadMegaMetalKernel,
    le32: GatedResidualReadMegaMetalKernel,
}

struct MegaPipelines {
    read: MegaTierPipelines,
    write_read: MegaTierPipelines,
}

struct StagedPipelines {
    norm_read: GatedResidualReadNormMetalKernel,
    norm_write_read: GatedResidualReadNormMetalKernel,
    down_small: GatedResidualReadDownMetalKernel,
    down_large: GatedResidualReadDownMetalKernel,
    down_narrow: Option<GatedResidualReadDownMetalKernel>,
    up: GatedResidualReadUpMetalKernel,
}

pub struct MetalGatedResidualReadKernel {
    model_dim: u32,
    stream_count: u32,
    low_rank_dim: u32,
    has_write_gate: bool,
    weights_format: GatedResidualWeightsFormat,
    supports_mxu: bool,
    gpu_core_count: u32,
    down_k_splits: u32,
    write_k_splits: u32,
    mega: Option<MegaPipelines>,
    staged: StagedPipelines,
}

impl MetalGatedResidualReadKernel {
    fn compute_mega_schedule(
        max_workers: u32,
        model_dim: u32,
        stream_count: u32,
        low_rank_dim: u32,
        has_write_gate: bool,
    ) -> (u32, u32, u32) {
        let stream_dim = stream_count * model_dim;
        let total_k_groups = (stream_dim / GROUP_SIZE).max(1);
        let down_blocks = (low_rank_dim / 32).max(1);
        let up_blocks = (model_dim / 32).max(1);

        // Size the persistent grid up to 2 * gpu_core_count TGs x 8 SGs, never launching more TGs than
        // the kernel's natural phase parallelism (down_tasks + write_k_splits, up_blocks).
        let max_splits = (max_workers / down_blocks).clamp(1, total_k_groups);
        let down_k_splits = if max_splits >= 8 && total_k_groups.is_multiple_of(32) {
            8
        } else if max_splits >= 4 && total_k_groups.is_multiple_of(16) {
            4
        } else {
            max_splits
        };
        let down_tasks = down_blocks * down_k_splits;
        let write_k_splits = if has_write_gate {
            // Target 32 groups per W_write worker, or 8 K=32 steps per SIMD group.
            let natural_splits = total_k_groups.div_ceil(32).max(1);
            let free_workers = max_workers.saturating_sub(down_tasks);
            let cap = if free_workers >= 1 {
                free_workers
            } else {
                max_workers
            };
            natural_splits.min(cap).clamp(1, total_k_groups)
        } else {
            0
        };
        let workers = max_workers.min((down_tasks + write_k_splits).max(up_blocks)).max(1);
        (workers, down_k_splits, write_k_splits)
    }

    fn down_kernel(
        &self,
        batch_dim: u32,
    ) -> &GatedResidualReadDownMetalKernel {
        let tiles_per_core = |tile_tokens: u32| {
            (batch_dim.div_ceil(tile_tokens) * (self.low_rank_dim / GROUP_SIZE)) as f32 / self.gpu_core_count as f32
        };
        match &self.staged.down_narrow {
            Some(_) if tiles_per_core(64) > LARGE_DOWN_TILES_PER_CORE => &self.staged.down_large,
            Some(narrow) if tiles_per_core(32) > NARROW_DOWN_TILES_PER_CORE => narrow,
            Some(_) => &self.staged.down_small,
            None if batch_dim > 512 => &self.staged.down_large,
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
        assert!(model_dim.is_multiple_of(GROUP_SIZE), "model_dim ({model_dim}) must be a multiple of {GROUP_SIZE}");
        assert!(
            low_rank_dim.is_multiple_of(GROUP_SIZE),
            "low_rank_dim ({low_rank_dim}) must be a multiple of {GROUP_SIZE}"
        );
        assert!(stream_count <= 8, "stream_count ({stream_count}) must be <= 8");

        let max_workers = 2 * context.gpu_core_count;
        let (workers, down_k_splits, write_k_splits) =
            Self::compute_mega_schedule(max_workers, model_dim, stream_count, low_rank_dim, has_write_gate);
        let matmul = MetalMatmul::best_for(context);

        let mega = if context.supports_dynamic_caching {
            let make_tiers = |has_pending_write| -> Result<MegaTierPipelines, MetalError> {
                let make_mega = |tier| {
                    GatedResidualReadMegaMetalKernel::new(
                        context,
                        matmul,
                        weights_format,
                        tier,
                        down_k_splits,
                        write_k_splits,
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
                Ok(MegaTierPipelines {
                    le8: make_mega(GatedResidualBatchTier::Le8)?,
                    le16: make_mega(GatedResidualBatchTier::Le16)?,
                    le32: make_mega(GatedResidualBatchTier::Le32)?,
                })
            };
            Some(MegaPipelines {
                read: make_tiers(false)?,
                write_read: make_tiers(true)?,
            })
        } else {
            None
        };

        let make_norm = |has_pending_write| {
            GatedResidualReadNormMetalKernel::new(
                context,
                matmul,
                weights_format,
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
            norm_read: make_norm(false)?,
            norm_write_read: make_norm(true)?,
            down_small: make_down(2, false)?,
            down_large: make_down(2, true)?,
            down_narrow: (matmul == MetalMatmul::Mxu16x16x16 && weights_format == GatedResidualWeightsFormat::Int8H32)
                .then(|| make_down(1, true))
                .transpose()?,
            up: GatedResidualReadUpMetalKernel::new(
                context,
                matmul,
                weights_format,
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
            supports_mxu: context.supports_mxu,
            gpu_core_count: context.gpu_core_count,
            down_k_splits,
            write_k_splits,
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
        if !context.supports_mxu {
            return Ok(());
        }
        let stream_dim = self.stream_count * self.model_dim;
        let prepare = GatedResidualPrepareWeightsMetalKernel::new(context, self.weights_format)?;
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
        write_gates: Option<&mut <Metal as Backend>::ScratchBuffer>,
        command_buffer: &mut MetalCommandBufferEncoding,
    ) -> Result<(), MetalError> {
        let is_int8 = self.weights_format == GatedResidualWeightsFormat::Int8H32;
        let use_w8a8 = is_int8 && self.supports_mxu;
        let stream_dim = self.stream_count * self.model_dim;
        let act_dtype = if use_w8a8 {
            DataType::I8
        } else {
            DataType::BF16
        };

        let down_blocks = self.low_rank_dim / 32;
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

        let (prev_write_gates, prev_update) = match pending_write {
            Some(GatedResidualPendingWrite {
                write_gates,
                update,
            }) => (Some(write_gates), Some(update)),
            None => (None, None),
        };
        let has_pending_write = prev_write_gates.is_some();

        if let Some(mega) = &self.mega
            && batch_dim <= MEGA_MAX_BATCH
        {
            let mut down_partials = (self.down_k_splits > 1)
                .then(|| {
                    command_buffer
                        .allocate_scratch_for_shape(&[down_blocks, batch_dim, self.down_k_splits, 32], DataType::F32)
                })
                .transpose()?;
            let mut write_partials = (self.has_write_gate && self.write_k_splits > 0)
                .then(|| {
                    command_buffer
                        .allocate_scratch_for_shape(&[self.write_k_splits, batch_dim, self.stream_count], DataType::F32)
                })
                .transpose()?;

            let mut xn = command_buffer.allocate_scratch_for_shape(&[batch_dim, stream_dim], DataType::BF16)?;
            // Normalization, hidden blocks, write gates, then one arrival counter per down block.
            let counter_slots = (3 + down_blocks) as usize;
            let mut counters = command_buffer.allocate_constant(counter_slots * 16 * size_of::<u32>())?;
            counters.as_slice_mut::<u32>().fill(0);

            let scratch = GatedResidualReadScratch {
                xn: &mut xn,
                xn_rot: xn_rot.as_mut(),
                xn_rot_scales: xn_rot_scales.as_mut(),
                hidden: &mut hidden,
                hidden_scales: hidden_scales.as_mut(),
                down_partials: down_partials.as_mut(),
                write_partials: write_partials.as_mut(),
            };

            let tiers = if has_pending_write {
                &mega.write_read
            } else {
                &mega.read
            };
            let kernel = if batch_dim <= 8 {
                &tiers.le8
            } else if batch_dim <= 16 {
                &tiers.le16
            } else {
                &tiers.le32
            };
            kernel.encode(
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

        // Non-persistent staged path (prefill batch_dim > 32 or pre-M3).
        let norm_kernel = if has_pending_write {
            &self.staged.norm_write_read
        } else {
            &self.staged.norm_read
        };
        let mut xn = (!use_w8a8)
            .then(|| command_buffer.allocate_scratch_for_shape(&[batch_dim, stream_dim], DataType::BF16))
            .transpose()?;
        let mut row_inv_rms = use_w8a8
            .then(|| command_buffer.allocate_scratch_for_shape(&[batch_dim, self.stream_count], DataType::F32))
            .transpose()?;
        norm_kernel.encode(
            stream.reborrow(),
            prev_write_gates,
            prev_update,
            weights,
            xn.as_mut(),
            xn_rot.as_mut(),
            xn_rot_scales.as_mut(),
            row_inv_rms.as_mut(),
            write_gates,
            batch_dim,
            command_buffer,
        );
        let down_act = xn_rot.as_ref().or(xn.as_ref()).unwrap();
        self.down_kernel(batch_dim).encode(
            down_act,
            xn_rot_scales.as_ref(),
            weights,
            &mut hidden,
            hidden_scales.as_mut(),
            batch_dim,
            command_buffer,
        );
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
