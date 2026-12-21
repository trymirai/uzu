use std::sync::Arc;

use crate::{
    backends::{
        common::{
            BufferMut, BufferRef, CommandBufferEncoding,
            gpu_types::{
                gemm::{GemmBPrologueKind, GemmDTransform},
                hadamard_order::HADAMARD_TRANSFORM_BLOCK_SIZE,
            },
            kernel::{
                kernel_cache::KernelCache,
                matmul::{ActivationFormat, MatmulA, MatmulArguments, MatmulOutput, MatmulShape, WeightFormat},
            },
        },
        metal::{
            Metal,
            command_buffer::MetalCommandBufferEncoding,
            context::MetalContext,
            error::MetalError,
            gpu_types::gemm::GemmBLayout,
            kernel::{
                GemvMetalKernel, GemvMxuTiledMetalKernel,
                matmul::{
                    MatmulMetalError,
                    gemv::policy::{self, DEFAULT_RESULTS_PER_SIMDGROUP, FP_K_BLOCK, GemvTile},
                    weight_block_k,
                    weights::{WeightBuffers, WeightSpec},
                },
            },
        },
    },
    data_type::DataType,
};

const GEMV_MAX_BATCH: u32 = 8;
const QUANT_K_BLOCK_BYTES: u32 = 256;
const MXU_TILED_KERNEL_MIN_K: u32 = 2048;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct GemvSpecialization {
    weights: WeightSpec,
    output_transform: GemmDTransform,
    input_aligned: bool,
    tile: GemvTile,
    gathered: bool,
    gemm_b_layout: GemmBLayout,
    full_tile: bool,
    use_w8_fast_path: bool,
}

impl GemvSpecialization {
    pub fn select_shape(
        shape: &MatmulShape,
        gemm_b_layout: GemmBLayout,
        weights_data_type: DataType,
        input_data_type: DataType,
        output_data_type: DataType,
        gpu_core_count: u32,
    ) -> Option<Self> {
        let bf16_io = input_data_type == DataType::BF16 && output_data_type == DataType::BF16;
        let tile = match shape.b {
            WeightFormat::FullPrecision => {
                let input_aligned = shape.k.is_multiple_of(FP_K_BLOCK);
                policy::fp_tile(shape.m, shape.n, shape.k, input_aligned, shape.gathered)
            },
            WeightFormat::Affine(q) => {
                let block_k = weight_block_k(q);
                if shape.gathered {
                    policy::gathered_tile(q.bits, block_k, shape.m, shape.n)?
                } else if gemm_b_layout == GemmBLayout::InterleavedRows && shape.m == 1 {
                    policy::interleaved_rows_tile(block_k, shape.k)?
                } else {
                    policy::quantized_tile(q.bits, block_k, shape.m, shape.n, bf16_io)?
                }
            },
            WeightFormat::Trellis(_) => return None,
        };
        let mut specialization = Self::select_tile(shape, gemm_b_layout, tile)?;
        specialization.use_w8_fast_path = gemm_b_layout == GemmBLayout::MxuTiled
            && specialization.weights.bits == 8
            && specialization.weights.kind == GemmBPrologueKind::ScaleSymmetricDequant
            && shape.m == 1
            && !shape.gathered
            && shape.n.is_multiple_of(32)
            && bf16_io
            && weights_data_type == DataType::BF16
            && shape.k >= MXU_TILED_KERNEL_MIN_K
            && shape.n >= 32 * gpu_core_count;
        Some(specialization)
    }

    pub fn select_tile(
        shape: &MatmulShape,
        gemm_b_layout: GemmBLayout,
        tile: GemvTile,
    ) -> Option<Self> {
        if !shape.b_transpose || shape.a != ActivationFormat::Bf16 {
            return None;
        }
        let weights = WeightSpec::new(shape.b)?;
        let is_quant = weights.kind != GemmBPrologueKind::FullPrecision;
        let block_size = if is_quant {
            if shape.b_leading_dimension.is_some()
                || (weights.bits == 2 && gemm_b_layout == GemmBLayout::MxuTiled && !shape.gathered)
            {
                return None;
            }
            QUANT_K_BLOCK_BYTES * 8 / weights.bits
        } else {
            if shape.b_leading_dimension.is_some_and(|ld| ld != shape.k)
                || shape.n < DEFAULT_RESULTS_PER_SIMDGROUP
                || shape.m > GEMV_MAX_BATCH
            {
                return None;
            }
            FP_K_BLOCK
        };
        let prefer_bounded_input_loads =
            is_quant && tile.input_row_tile == 1 && gemm_b_layout == GemmBLayout::MxuTiled && !shape.gathered;
        let input_aligned = shape.k.is_multiple_of(block_size) && !prefer_bounded_input_loads;
        let batched_quantized_tile = is_quant && tile.input_row_tile > 1;
        let symmetric_w4 = weights.bits == 4 && weights.kind == GemmBPrologueKind::ScaleSymmetricDequant;
        if batched_quantized_tile && (shape.gathered || !input_aligned || symmetric_w4) {
            return None;
        }
        let output_transform = shape.d_transform;
        let tile = if output_transform.contains(GemmDTransform::RHT) {
            if !shape.n.is_multiple_of(HADAMARD_TRANSFORM_BLOCK_SIZE) {
                return None;
            }
            if tile.output_row_tile() == HADAMARD_TRANSFORM_BLOCK_SIZE {
                tile
            } else if is_quant {
                GemvTile::quantized_output_tile(
                    4,
                    HADAMARD_TRANSFORM_BLOCK_SIZE,
                    tile.input_row_tile,
                    tile.reduction_lanes,
                    tile.group_lanes,
                )
            } else {
                GemvTile::quantized(8, 4, tile.input_row_tile, 32, 1)
            }
        } else {
            tile
        };
        Some(Self {
            weights,
            output_transform,
            input_aligned,
            tile,
            gathered: shape.gathered,
            gemm_b_layout,
            full_tile: full_tile(shape, tile)
                && (gemm_b_layout != GemmBLayout::MxuTiled || shape.gathered || shape.n.is_multiple_of(32)),
            use_w8_fast_path: false,
        })
    }

    pub fn input_row_tile(&self) -> u32 {
        self.tile.input_row_tile
    }

    pub fn output_row_tile(&self) -> u32 {
        self.tile.output_row_tile()
    }

    fn create_pipeline(
        &self,
        context: &MetalContext,
        weights_data_type: DataType,
        input_data_type: DataType,
        output_data_type: DataType,
    ) -> Result<GemvMetalKernel, MetalError> {
        GemvMetalKernel::new(
            context,
            input_data_type,
            weights_data_type,
            output_data_type,
            self.weights.kind,
            self.weights.block_k,
            self.weights.bits,
            self.tile.k_split,
            self.input_aligned,
            self.tile.input_row_tile,
            self.tile.output_row_tile(),
            self.tile.reduction_lanes,
            self.tile.group_lanes,
            self.tile.num_simdgroups,
            self.output_transform,
            self.gathered,
            self.weights.signed_codes,
            self.gemm_b_layout,
            self.full_tile,
        )
    }
}

fn full_tile(
    shape: &MatmulShape,
    tile: GemvTile,
) -> bool {
    shape.m.is_multiple_of(tile.input_row_tile) && shape.n.is_multiple_of(tile.output_row_tile())
}

/// GEMV pipelines compiled on first use.
pub struct GemvKernel {
    weights_data_type: DataType,
    input_data_type: DataType,
    output_data_type: DataType,
    pipelines: KernelCache<GemvSpecialization, GemvMetalKernel>,
    mxu_tiled_pipelines: KernelCache<GemvSpecialization, GemvMxuTiledMetalKernel>,
}

impl GemvKernel {
    pub fn new(
        weights_data_type: DataType,
        input_data_type: DataType,
        output_data_type: DataType,
    ) -> Self {
        Self {
            weights_data_type,
            input_data_type,
            output_data_type,
            pipelines: KernelCache::default(),
            mxu_tiled_pipelines: KernelCache::default(),
        }
    }

    fn get_or_create(
        &self,
        context: &MetalContext,
        specialization: GemvSpecialization,
    ) -> Result<Arc<GemvMetalKernel>, MatmulMetalError> {
        Ok(self.pipelines.get_or_try_insert(specialization, || {
            specialization.create_pipeline(context, self.weights_data_type, self.input_data_type, self.output_data_type)
        })?)
    }

    pub fn encode(
        &self,
        arguments: MatmulArguments<
            '_,
            Metal,
            impl BufferRef<Metal>,
            impl BufferRef<Metal>,
            impl BufferMut<Metal>,
            impl BufferRef<Metal>,
        >,
        specialization: GemvSpecialization,
        command_buffer: &mut MetalCommandBufferEncoding,
    ) -> Result<(), MatmulMetalError> {
        let MatmulArguments {
            a,
            b,
            output,
            m,
            n,
            k,
            gather,
            ..
        } = arguments;
        let output_row_stride = output.checked_row_stride(n)?;
        let MatmulOutput {
            values: mut d,
            ops,
            ..
        } = output;
        let ab_scale = ops.ab_scale;
        let output_bias = ops.bias;
        let rht_factors = ops.rht_factors;
        let soft_cap = ops.soft_cap;
        let MatmulA::FullPrecision {
            values: a,
            offset: a_offset,
        } = a
        else {
            return Err(MatmulMetalError::IncompatibleA {
                path: "Gemv",
                reason: "prepared int8 activations require GEMM",
            });
        };

        let Some(weights) = WeightBuffers::new(b) else {
            return Err(MatmulMetalError::UnsupportedLayout {
                path: "Gemv",
            });
        };
        let a = a.subrange(a_offset..);
        // Tiled weights permute rows within each physical group of 32.
        let traversed_rows = if specialization.gemm_b_layout == GemmBLayout::MxuTiled && !specialization.gathered {
            n.next_multiple_of(32)
        } else {
            n
        };
        let output_group_count = traversed_rows.div_ceil(specialization.output_row_tile());
        let context = command_buffer.context();
        if specialization.use_w8_fast_path {
            let Some(scales) = weights.scales else {
                return Err(MatmulMetalError::UnsupportedLayout {
                    path: "Gemv",
                });
            };
            let pipeline = self.mxu_tiled_pipelines.get_or_try_insert(specialization, || {
                GemvMxuTiledMetalKernel::new(
                    context,
                    specialization.weights.block_k,
                    specialization.output_transform,
                    specialization.weights.signed_codes,
                )
            })?;
            pipeline.encode(
                weights.values,
                scales,
                a,
                d.reborrow(),
                output_bias,
                rht_factors,
                k,
                n,
                ab_scale,
                weights.scale_strides.output_stride,
                weights.scale_strides.group_stride,
                soft_cap,
                command_buffer,
            );
            return Ok(());
        }
        let pipeline = self.get_or_create(context, specialization)?;
        pipeline.encode(
            weights.values,
            weights.scales,
            weights.zero_points,
            weights.biases,
            a,
            d.reborrow(),
            output_bias,
            rht_factors,
            gather.map(|gather| gather.indices),
            k,
            n,
            output_row_stride,
            m,
            ab_scale,
            output_group_count,
            weights.scale_strides.output_stride,
            weights.scale_strides.group_stride,
            weights.zero_point_strides.output_stride,
            weights.zero_point_strides.group_stride,
            soft_cap,
            gather.map(|gather| gather.first_row),
            gather.map(|gather| gather.row_count),
            command_buffer,
        );

        Ok(())
    }
}
