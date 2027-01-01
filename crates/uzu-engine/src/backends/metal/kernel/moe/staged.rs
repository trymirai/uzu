use crate::{
    backends::{
        common::{Backend, BufferMut, BufferRef, CommandBufferEncoding, CpuBuffer, gpu_types::moe::MoeExpertFormat},
        metal::{
            Metal,
            command_buffer::MetalCommandBufferEncoding,
            context::MetalContext,
            error::MetalError,
            gpu_types::matmul::MetalMatmul,
            kernel::{
                MoeDownMetalKernel, MoeGateUpMetalKernel, MoeGroupExpertsMetalKernel, MoePrepareInputMetalKernel,
                MoeRouterLogitsMetalKernel, MoeSelectExpertsMetalKernel, MoeSelectTreeSetMetalKernel,
                moe::{MoeDispatch, MoeShape},
            },
        },
    },
    data_type::DataType,
};

// Grouped dispatches select and index token/expert pairs. Direct dispatches
// use the selected IDs themselves as the work list.
struct RouteKernels {
    select: MoeSelectExpertsMetalKernel,
    gate_up: MoeGateUpMetalKernel,
    down: MoeDownMetalKernel,
}

pub(super) struct MoeStaged {
    pub(super) packed_simd8: bool,
    chunk_size: u32,
    gate_groups: u32,
    down_groups: u32,
    activation_dtype: DataType,
    logits: MoeRouterLogitsMetalKernel,
    prepare: Option<MoePrepareInputMetalKernel>,
    select_tree_set: Option<MoeSelectTreeSetMetalKernel>,
    group: MoeGroupExpertsMetalKernel,
    direct: Option<RouteKernels>,
    grouped: RouteKernels,
}

impl MoeStaged {
    pub(super) fn new(
        context: &MetalContext,
        shape: &MoeShape,
        needs_direct: bool,
    ) -> Result<Self, MetalError> {
        let model = shape.model_dim;
        let hidden = shape.hidden_dim;
        let shared = shape.num_shared_experts;
        let routed = shape.num_routed_total_experts;
        let top_k = shape.num_routed_active_experts;
        let active = shape.num_active_experts();
        let format = shape.expert_format;
        let activation = shape.activation;
        let (gate_min, gate_max) = activation.gate_clipping.unwrap_or((f32::NEG_INFINITY, f32::INFINITY));
        let (up_min, up_max) = activation.up_clipping.unwrap_or((f32::NEG_INFINITY, f32::INFINITY));
        let matmul = MetalMatmul::best_for(context);
        let packed_m = format == MoeExpertFormat::MiraiM && model.is_multiple_of(64) && hidden.is_multiple_of(64);
        let int8_mxu = matmul.is_mxu() && (packed_m || format == MoeExpertFormat::MiraiS);
        let packed_simd8 = needs_direct && packed_m;
        let chunk_size = matmul.moe_chunk_size(format);
        let needs_prepare = format == MoeExpertFormat::MiraiS || int8_mxu || packed_simd8;
        // Gate/up uses a whole threadgroup. Down uses one SIMD group
        // per block except for the 128-channel MiraiS transform.
        let (gate_blocks, down_blocks) = match format {
            MoeExpertFormat::MiraiS => (hidden / 128, model / 128),
            _ if int8_mxu => (hidden / 64, model / 32),
            _ if packed_simd8 => (hidden / 32, model / 8),
            _ => (hidden / 32, model / 16),
        };
        let kernels = |rows| -> Result<RouteKernels, MetalError> {
            Ok(RouteKernels {
                select: MoeSelectExpertsMetalKernel::new(
                    context,
                    model,
                    shared,
                    routed,
                    top_k,
                    shape.has_shared_gate,
                    shape.routing_mode,
                    shape.weight_scale,
                    rows,
                )?,
                gate_up: MoeGateUpMetalKernel::new(
                    context,
                    matmul,
                    if packed_simd8 {
                        8
                    } else {
                        4
                    },
                    model,
                    hidden,
                    shared,
                    routed,
                    active,
                    format,
                    int8_mxu,
                    rows,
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
                    gate_blocks,
                )?,
                down: MoeDownMetalKernel::new(
                    context,
                    matmul,
                    model,
                    hidden,
                    shared,
                    routed,
                    active,
                    format,
                    int8_mxu,
                    rows,
                    packed_simd8,
                    down_blocks,
                )?,
            })
        };
        Ok(Self {
            chunk_size,
            gate_groups: gate_blocks,
            down_groups: if format == MoeExpertFormat::MiraiS {
                down_blocks
            } else {
                down_blocks.div_ceil(4)
            },
            packed_simd8,
            activation_dtype: if int8_mxu {
                DataType::I8
            } else if packed_simd8 {
                DataType::F16
            } else {
                DataType::BF16
            },
            prepare: needs_prepare
                .then(|| MoePrepareInputMetalKernel::new(context, model, format, int8_mxu))
                .transpose()?,
            logits: MoeRouterLogitsMetalKernel::new(
                context,
                matmul,
                if packed_simd8 && model >= 1024 {
                    16
                } else {
                    1
                },
                model,
                routed,
                shape.has_router_bias,
            )?,
            select_tree_set: shape
                .mass_floor
                .map(|mass_floor| {
                    MoeSelectTreeSetMetalKernel::new(
                        context,
                        model,
                        shared,
                        routed,
                        shape.num_routed_active_experts,
                        shape.has_shared_gate,
                        shape.weight_scale,
                        mass_floor,
                        chunk_size,
                    )
                })
                .transpose()?,
            group: MoeGroupExpertsMetalKernel::new(context, routed, chunk_size)?,
            direct: needs_direct.then(|| kernels(1)).transpose()?,
            grouped: kernels(chunk_size)?,
        })
    }

    pub(super) fn encode(
        &self,
        dispatch: MoeDispatch<'_>,
        mut expert_ids: impl BufferMut<Metal>,
        cb: &mut MetalCommandBufferEncoding,
    ) -> Result<(), MetalError> {
        let shape = dispatch.shape;
        let batch = dispatch.batch;
        let routed = shape.num_routed_total_experts;
        let active = shape.num_active_experts();
        // A tree can skip slots, so it always needs a work list.
        let direct = self.direct.as_ref().filter(|_| {
            dispatch.trie.is_none()
                && match shape.expert_format {
                    MoeExpertFormat::MiraiM if self.packed_simd8 => batch == 1,
                    MoeExpertFormat::MiraiS => batch <= 4,
                    _ => batch * active < 2 * (routed + shape.num_shared_experts),
                }
        });
        let kernels = direct.unwrap_or(&self.grouped);
        let mut logits = cb.allocate_scratch_for_shape(&[batch, routed], DataType::F32)?;
        self.logits.encode(
            dispatch.input,
            dispatch.weights.router_weights,
            dispatch.weights.router_bias,
            &mut logits,
            batch,
            cb,
        );

        let (initial_chunks, mut grouped) = if direct.is_some() {
            (batch * active, None)
        } else {
            // Reserve space after the shared prefix. Each nonempty expert needs
            // one entry and each extra entry requires another chunk_size pairs.
            let shared_chunks = shape.num_shared_experts * batch.div_ceil(self.chunk_size);
            let pairs = batch * shape.num_routed_active_experts;
            let nonempty = routed.min(pairs);
            let max_chunks = nonempty + (pairs - nonempty) / self.chunk_size;
            let routes =
                cb.allocate_scratch_for_shape(&[batch * routed + shared_chunks + max_chunks], DataType::U32)?;
            let mut counts = cb.allocate_constant(routed as usize * size_of::<u32>())?;
            counts.as_slice_mut::<u32>().fill(0);
            (shared_chunks, Some((routes, counts)))
        };

        // Overlap [gate_groups, chunks, 1] and [chunks, 1, down_groups].
        // Reserving a chunk in the work list grows both grids with one atomic.
        let mut grid = cb.allocate_constant(size_of::<[u32; 4]>())?;
        grid.copyin(&[self.gate_groups, initial_chunks, 1, self.down_groups]);
        let mut chunk_count = grid.subrange_mut(size_of::<u32>()..2 * size_of::<u32>());
        if let Some(trie) = dispatch.trie {
            let (routes, counts) = grouped.as_mut().unwrap();
            let scratch_floats = batch as usize * (routed + shape.num_routed_active_experts + 3) as usize;
            let mut tree_scratch = cb.allocate_scratch(scratch_floats * size_of::<f32>())?;
            self.select_tree_set.as_ref().unwrap().encode(
                dispatch.input,
                dispatch.weights.gate_weights,
                &logits,
                trie,
                &mut tree_scratch,
                expert_ids.reborrow(),
                &mut *dispatch.expert_scores,
                routes,
                counts,
                chunk_count.reborrow(),
                batch,
                cb,
            );
        } else {
            let (routes, counts) = grouped.as_mut().map(|(routes, counts)| (routes, counts)).unzip();
            kernels.select.encode(
                dispatch.input,
                dispatch.weights.gate_weights,
                dispatch.weights.expert_bias,
                &mut logits,
                expert_ids.reborrow(),
                &mut *dispatch.expert_scores,
                routes,
                counts,
                direct.is_none().then(|| chunk_count.reborrow()),
                batch,
                cb,
            );
        }

        if let Some((mut routes, counts)) = grouped {
            if batch > self.chunk_size {
                self.group.encode(&mut routes, &counts, chunk_count, batch, cb);
            }
            self.project(kernels, dispatch, &routes, Some(&counts), &grid, cb)
        } else {
            self.project(kernels, dispatch, expert_ids.as_ref(), None, &grid, cb)
        }
    }

    fn project(
        &self,
        kernels: &RouteKernels,
        dispatch: MoeDispatch<'_>,
        routes: impl BufferRef<Metal>,
        counts: Option<&<Metal as Backend>::ConstantBuffer>,
        grid: impl BufferRef<Metal>,
        cb: &mut MetalCommandBufferEncoding,
    ) -> Result<(), MetalError> {
        let MoeDispatch {
            shape,
            input,
            weights,
            tail_biting,
            batch,
            contributions,
            ..
        } = dispatch;
        let mut activations = shape.activations(batch, self.activation_dtype, cb)?;
        let mut prepared;
        let input = if let Some(prepare) = &self.prepare {
            prepared = cb.allocate_scratch_for_shape(&[batch, shape.model_dim], self.activation_dtype)?;
            prepare.encode(input, weights.up_input_signs, &mut prepared, activations.input_scales.as_mut(), batch, cb);
            &prepared
        } else {
            input
        };
        kernels.gate_up.encode(
            input,
            weights,
            tail_biting.map(|(up, _)| up),
            routes,
            counts,
            activations.input_scales.as_ref(),
            &mut activations.hidden,
            activations.hidden_scales.as_mut(),
            batch,
            grid,
            cb,
        );
        kernels.down.encode(
            &activations.hidden,
            weights,
            tail_biting.map(|(_, down)| down),
            routes,
            counts,
            activations.hidden_scales.as_ref(),
            contributions,
            batch,
            grid.subrange(size_of::<u32>()..),
            cb,
        );
        Ok(())
    }
}
