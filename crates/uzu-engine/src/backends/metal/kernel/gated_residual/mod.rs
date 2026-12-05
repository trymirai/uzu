use std::collections::{HashMap, hash_map::Entry};

use parking_lot::Mutex;

use crate::{
    backends::{
        common::{
            Backend, BufferMut, BufferRef, CommandBufferEncoding, CommandBufferExecutable, CommandBufferPending,
            Context, CpuBuffer, gpu_types::gated_residual::GatedResidualReadWeights,
            kernel::gated_residual::GatedResidualReadKernel,
        },
        metal::{
            Metal,
            command_buffer::MetalCommandBufferEncoding,
            context::MetalContext,
            error::MetalError,
            gpu_types::gated_residual::GatedResidualMatmul,
            kernel::{
                GatedResidualDownMetalKernel, GatedResidualLowRankMetalKernel, GatedResidualMegaMetalKernel,
                GatedResidualNormMetalKernel, GatedResidualPrepareWeightsMetalKernel, GatedResidualUpMixMetalKernel,
            },
        },
    },
    data_type::DataType,
};

struct Shape {
    model_dim: u32,
    stream_count: u32,
    low_rank_dim: u32,
    has_injection: bool,
    has_mix_rht: bool,
    epsilon: f32,
    scale_offset: f32,
}

struct MatmulPipelines {
    mega: GatedResidualMegaMetalKernel,
    down: GatedResidualDownMetalKernel,
    up_mix: GatedResidualUpMixMetalKernel,
}

struct State {
    pipelines: HashMap<GatedResidualMatmul, MatmulPipelines>,
    down_accum: <Metal as Backend>::GlobalBufferCpuGpu,
    inj_accum: Option<<Metal as Backend>::GlobalBufferCpuGpu>,
    sync_buf: <Metal as Backend>::GlobalBufferCpuGpu,
    next_slot: u32,
}

pub struct MetalGatedResidualReadKernel {
    shape: Shape,
    norm: GatedResidualNormMetalKernel,
    low_rank: GatedResidualLowRankMetalKernel,
    state: Mutex<State>,
}

fn select_matmul(
    context: &MetalContext,
    row_count: u32,
) -> GatedResidualMatmul {
    if context.supports_mxu_narrow_tile_sizes && row_count <= 8 {
        GatedResidualMatmul::Mxu8x16x16
    } else if context.supports_mxu {
        GatedResidualMatmul::Mxu16x16x16
    } else {
        GatedResidualMatmul::Simd
    }
}

impl GatedResidualReadKernel for MetalGatedResidualReadKernel {
    type Backend = Metal;

    fn supported(
        _context: &MetalContext,
        model_dim: u32,
        stream_count: u32,
        low_rank_dim: u32,
    ) -> Result<bool, MetalError> {
        let stream_dim = stream_count * model_dim;
        Ok(model_dim >= 32
            && model_dim.is_multiple_of(32)
            && (1..=4).contains(&stream_count)
            && low_rank_dim >= 64
            && low_rank_dim.is_multiple_of(64)
            && stream_dim.is_multiple_of(64))
    }

    fn new(
        context: &MetalContext,
        model_dim: u32,
        stream_count: u32,
        low_rank_dim: u32,
        has_injection: bool,
        has_mix_rht: bool,
        epsilon: f32,
        scale_offset: f32,
    ) -> Result<Self, MetalError> {
        let norm = GatedResidualNormMetalKernel::new(context, model_dim, stream_count, epsilon, scale_offset)?;
        let low_rank = GatedResidualLowRankMetalKernel::new(context, stream_count, low_rank_dim, has_injection)?;
        // Ping-pong double-buffered workspace (2 slots) -> zero end-of-kernel rearm barrier!
        let mut down_accum = context.create_buffer_cpu_gpu(2 * 16 * low_rank_dim as usize * size_of::<f32>())?;
        down_accum.as_slice_mut::<u32>().fill(0);
        let inj_accum = has_injection
            .then(|| -> Result<_, MetalError> {
                let mut buf = context.create_buffer_cpu_gpu(2 * 16 * stream_count as usize * size_of::<f32>())?;
                buf.as_slice_mut::<u32>().fill(0);
                Ok(buf)
            })
            .transpose()?;
        let mut sync_buf = context.create_buffer_cpu_gpu(2 * 96 * size_of::<u32>())?;
        sync_buf.as_slice_mut::<u32>().fill(0);
        Ok(Self {
            shape: Shape {
                model_dim,
                stream_count,
                low_rank_dim,
                has_injection,
                has_mix_rht,
                epsilon,
                scale_offset,
            },
            norm,
            low_rank,
            state: Mutex::new(State {
                pipelines: HashMap::new(),
                down_accum,
                inj_accum,
                sync_buf,
                next_slot: 0,
            }),
        })
    }

    async fn prepare_weights(
        &self,
        down_weights: &mut <Metal as Backend>::GlobalGpuBuffer,
        up_weights: &mut <Metal as Backend>::GlobalGpuBuffer,
        context: &MetalContext,
    ) -> Result<(), MetalError> {
        let s = &self.shape;
        let stream_dim = s.stream_count * s.model_dim;
        let mut cb = context.create_command_buffer(Some("prepare GatedResidual weights"), None)?;
        let mut packed_down = context.create_buffer_gpu(down_weights.size())?;
        let mut packed_up = context.create_buffer_gpu(up_weights.size())?;
        let prep = GatedResidualPrepareWeightsMetalKernel::new(context)?;
        prep.encode(&*down_weights, &mut packed_down, stream_dim, s.low_rank_dim, &mut cb);
        prep.encode(&*up_weights, &mut packed_up, s.low_rank_dim, stream_dim, &mut cb);
        cb.end_encoding().submit().wait_until_completed().await?;
        *down_weights = packed_down;
        *up_weights = packed_up;
        Ok(())
    }

    fn encode(
        &self,
        stream: impl BufferRef<Backend = Metal>,
        weights: GatedResidualReadWeights<'_, Metal>,
        mixed_output: impl BufferMut<Backend = Metal>,
        injection_output: Option<impl BufferMut<Backend = Metal>>,
        row_offset: u32,
        row_count: u32,
        command_buffer: &mut MetalCommandBufferEncoding,
    ) -> Result<(), MetalError> {
        if row_count == 0 {
            return Ok(());
        }

        let context = command_buffer.context();
        let s = &self.shape;
        let matmul = select_matmul(context, row_count);
        let mut state = self.state.lock();
        let state = &mut *state;
        let pipe = match state.pipelines.entry(matmul) {
            Entry::Occupied(entry) => entry.into_mut(),
            Entry::Vacant(entry) => entry.insert(MatmulPipelines {
                mega: GatedResidualMegaMetalKernel::new(
                    context,
                    matmul,
                    s.model_dim,
                    s.stream_count,
                    s.low_rank_dim,
                    s.has_injection,
                    s.has_mix_rht,
                    s.epsilon,
                    s.scale_offset,
                )?,
                down: GatedResidualDownMetalKernel::new(
                    context,
                    matmul,
                    s.model_dim,
                    s.stream_count,
                    s.low_rank_dim,
                    s.has_injection,
                )?,
                up_mix: GatedResidualUpMixMetalKernel::new(
                    context,
                    matmul,
                    s.model_dim,
                    s.stream_count,
                    s.low_rank_dim,
                    s.has_mix_rht,
                )?,
            }),
        };

        let stream_dim = s.stream_count * s.model_dim;
        let k_tiles = stream_dim / 16;
        let row_tiles = s.low_rank_dim / 16;
        let lr_blocks = s.low_rank_dim / 32;
        let ch_blocks = s.model_dim / 32;
        let m_tile = match matmul {
            GatedResidualMatmul::Mxu16x16x16 => 16u32,
            GatedResidualMatmul::Mxu8x16x16 => 8u32,
            GatedResidualMatmul::Simd => 4u32,
        };

        // 1-dispatch, 1-grid-barrier persistent megakernel for decode / specdec (row_count <= M_TILE, R <= 256).
        // Picks the largest k_splits (multiple of stream_count) with down_tgs + inj_tgs <= 2 * gpu_core_count and >= 8 tiles/part.
        if row_count <= m_tile && s.low_rank_dim <= 256 {
            let max_resident = 2 * context.gpu_core_count;
            let down_strips = row_tiles.div_ceil(8);
            let max_ks = (max_resident / down_strips).min(ch_blocks / down_strips).min(k_tiles / 8);
            let mut k_splits = (max_ks / s.stream_count) * s.stream_count;
            while k_splits >= s.stream_count {
                let down_tgs = down_strips * k_splits;
                let inj_tgs = if s.has_injection {
                    k_splits.div_ceil(8)
                } else {
                    0
                };
                if down_tgs + inj_tgs <= max_resident {
                    break;
                }
                k_splits -= s.stream_count;
            }
            if k_splits >= s.stream_count {
                let down_tgs = down_strips * k_splits;
                let inj_tgs = if s.has_injection {
                    k_splits.div_ceil(8)
                } else {
                    0
                };
                let workers = down_tgs + inj_tgs;
                let slot = state.next_slot;
                state.next_slot ^= 1;

                let mut norm_buf =
                    command_buffer.allocate_scratch_for_shape(&[row_count, stream_dim], DataType::BF16)?;

                pipe.mega.encode(
                    stream,
                    weights,
                    &mut norm_buf,
                    &mut state.down_accum,
                    state.inj_accum.as_mut(),
                    mixed_output,
                    injection_output,
                    &mut state.sync_buf,
                    row_offset,
                    row_count,
                    k_splits,
                    workers,
                    slot,
                    command_buffer,
                );
                return Ok(());
            }
        }

        // Multi-stage prefill path (unbounded grids + 2-panel NAX tiling).
        let down_step_m = if matmul == GatedResidualMatmul::Mxu16x16x16 {
            32
        } else {
            m_tile
        };
        let down_token_tiles = row_count.div_ceil(down_step_m);
        let up_token_tiles = row_count.div_ceil(m_tile);
        let total_row_tiles = row_tiles + u32::from(s.has_injection);
        let target_sgs = 8 * context.gpu_core_count;
        let k_splits = if row_count > 16 {
            1
        } else {
            (target_sgs / total_row_tiles).clamp(1, (stream_dim / 64).min(16))
        };
        let down_total_tgs = (total_row_tiles * k_splits * down_token_tiles).div_ceil(4);
        let inj_reduce_sgs = if s.has_injection {
            (row_count * s.stream_count).div_ceil(32)
        } else {
            0
        };
        let lr_total_tgs = (row_count * lr_blocks + inj_reduce_sgs).div_ceil(4);
        let up_total_groups = ch_blocks * up_token_tiles;

        let mut norm_buf = command_buffer.allocate_scratch_for_shape(&[row_count, stream_dim], DataType::BF16)?;

        self.norm.encode(stream, weights.norm_scales, &mut norm_buf, row_offset, row_count, command_buffer);

        let mut down_partials =
            command_buffer.allocate_scratch_for_shape(&[k_splits, row_count, s.low_rank_dim], DataType::F32)?;
        let mut inj_partials = s
            .has_injection
            .then(|| command_buffer.allocate_scratch_for_shape(&[k_splits, row_count, s.stream_count], DataType::F32))
            .transpose()?;

        pipe.down.encode(
            &norm_buf,
            weights,
            &mut down_partials,
            inj_partials.as_mut(),
            row_count,
            k_splits,
            down_total_tgs,
            command_buffer,
        );

        let mut low_rank_buf =
            command_buffer.allocate_scratch_for_shape(&[row_count, s.low_rank_dim], DataType::BF16)?;

        self.low_rank.encode(
            &down_partials,
            inj_partials.as_ref(),
            &mut low_rank_buf,
            injection_output,
            row_count,
            k_splits,
            lr_total_tgs,
            command_buffer,
        );

        pipe.up_mix.encode(&norm_buf, &low_rank_buf, weights, mixed_output, row_count, up_total_groups, command_buffer);
        Ok(())
    }
}
