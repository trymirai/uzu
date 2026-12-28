use std::{slice::from_ref, sync::Arc};

use crate::{
    backends::{
        common::{
            BufferMut, BufferRef, CommandBufferEncoding,
            gpu_types::{
                gemm::GemmDTransform, hadamard_order::HADAMARD_TRANSFORM_BLOCK_SIZE,
                quantization_method::QuantizationMethod,
            },
            kernel::{
                kernel_cache::KernelCache,
                matmul::{
                    ActivationFormat, Int8CodeLayout, MatmulA, MatmulArguments, MatmulB, MatmulDOps, MatmulOutput,
                    MatmulShape, QuantParamsLayout, TrellisLayout, WeightFormat,
                },
            },
        },
        metal::{
            Metal,
            buffer::MetalBufferExt,
            command_buffer::MetalCommandBufferEncoding,
            context::MetalContext,
            error::MetalError,
            gpu_types::{
                gemm::{GemmAPrologueKind, GemmAlignment, GemmBLayout},
                matmul::GemmParams,
            },
            kernel::{
                GemmMetalKernel, GemmSplitKReduceMetalKernel,
                matmul::{
                    MatmulMetalError,
                    gemm::{
                        GemmEngine, GemmPlan, GemmProblem, selection::outer_block_k,
                        specialization::GemmSpecialization, trellis::TrellisGemm,
                    },
                    matmul_metal_kernel::supports_integer_right_operand,
                    weight_block_k,
                    weights::WeightBuffers,
                },
            },
        },
    },
    data_type::DataType,
};

pub struct GemmKernel {
    weights_data_type: DataType,
    input_data_type: DataType,
    output_data_type: DataType,
    trellis: TrellisGemm,
    kernels: KernelCache<(GemmSpecialization, DataType), GemmMetalKernel>,
    split_k_reduce: KernelCache<(GemmDTransform, DataType, bool), GemmSplitKReduceMetalKernel>,
}

impl GemmKernel {
    pub fn requires_activation_group_sums(shape: &MatmulShape) -> bool {
        matches!(shape.b, WeightFormat::Affine(q) if q.method == QuantizationMethod::ScaleBias)
    }

    pub fn new(
        weights_data_type: DataType,
        input_data_type: DataType,
        output_data_type: DataType,
    ) -> Self {
        Self {
            weights_data_type,
            input_data_type,
            output_data_type,
            trellis: TrellisGemm::default(),
            kernels: KernelCache::default(),
            split_k_reduce: KernelCache::default(),
        }
    }

    fn get_or_create(
        &self,
        context: &MetalContext,
        specialization: GemmSpecialization,
        output_data_type: DataType,
    ) -> Result<Arc<GemmMetalKernel>, MetalError> {
        self.kernels.get_or_try_insert((specialization, output_data_type), || {
            GemmMetalKernel::new(
                context,
                self.input_data_type,
                self.weights_data_type,
                output_data_type,
                specialization.tiling,
                specialization.transpose_b,
                specialization.use_mxu,
                specialization.weights.kind,
                specialization.weights.bits,
                specialization.weights.block_k,
                specialization.a_prologue,
                specialization.a_group_size.unwrap_or(0),
                specialization.output_transform,
                specialization.alignment,
                specialization.weights.signed_codes,
                specialization.gemm_b_layout,
                specialization.hoist_row_metadata,
                specialization.stage_rht,
                specialization.stream_weights,
            )
        })
    }

    fn get_or_create_split_k_reduce(
        &self,
        context: &MetalContext,
        output_transform: GemmDTransform,
        partial_data_type: DataType,
        two_partitions: bool,
    ) -> Result<Arc<GemmSplitKReduceMetalKernel>, MetalError> {
        self.split_k_reduce.get_or_try_insert((output_transform, partial_data_type, two_partitions), || {
            GemmSplitKReduceMetalKernel::new(
                context,
                partial_data_type,
                self.output_data_type,
                output_transform,
                two_partitions,
            )
        })
    }

    pub fn problem(
        &self,
        shape: MatmulShape,
        context: &MetalContext,
    ) -> GemmProblem {
        GemmProblem::new(
            shape,
            self.weights_data_type,
            self.output_data_type,
            context.supports_mxu,
            context.gpu_core_count,
        )
    }

    pub fn encode_plan(
        &self,
        arguments: MatmulArguments<
            '_,
            Metal,
            impl BufferRef<Metal>,
            impl BufferRef<Metal>,
            impl BufferMut<Metal>,
            impl BufferRef<Metal>,
        >,
        plan: GemmPlan,
        command_buffer: &mut MetalCommandBufferEncoding,
    ) -> Result<(), MatmulMetalError> {
        let shape = MatmulShape::from_arguments(&arguments);
        self.problem(shape, command_buffer.context()).validate_engine(plan.engine)?;
        if matches!(shape.b, WeightFormat::Trellis(_)) {
            if self.output_data_type != DataType::BF16 {
                return Err(MatmulMetalError::UnsupportedDataType(self.output_data_type));
            }
            if matches!(shape.b, WeightFormat::Trellis(TrellisLayout::TailBiting(_)))
                && self.input_data_type != DataType::BF16
            {
                return Err(MatmulMetalError::UnsupportedDataType(self.input_data_type));
            }
            return self.trellis.encode_plan(arguments, shape, plan, command_buffer);
        }
        // TODO: remove after GatherGEMM is supported
        if shape.gathered {
            return Err(MatmulMetalError::UnsupportedGather {
                m: shape.m,
                n: shape.n,
            });
        }

        let MatmulArguments {
            a,
            b,
            mut output,
            ..
        } = arguments;
        let (m, n) = (shape.m, shape.n);
        let stride = output.checked_row_stride(n)?;
        if output.ops.rht_factors.is_some() && !n.is_multiple_of(HADAMARD_TRANSFORM_BLOCK_SIZE) {
            return Err(MatmulMetalError::UnsupportedLayout {
                path: "Gemm output RHT",
            });
        }
        if shape.a_is_quantized() && shape.d_transform.contains(GemmDTransform::SOFT_CAP) {
            return Err(MatmulMetalError::UnsupportedDOp {
                bit: GemmDTransform::SOFT_CAP,
                path: "Gemm int8 left operand",
            });
        }

        let (buffer, range) = output.values.reborrow().parts();
        let vector_aligned =
            buffer.gpu_address_subrange(range).start.is_multiple_of(4 * self.output_data_type.size_in_bytes() as u64);
        if plan.split_k == 1 || !vector_aligned || (stride != n && !(n.is_multiple_of(4) && stride.is_multiple_of(4))) {
            return self.encode_tiles(
                shape,
                GemmPlan {
                    split_k: 1,
                    ..plan
                },
                a,
                b,
                output,
                self.output_data_type,
                command_buffer,
            );
        }

        let split_k = plan.split_k;
        let elem = m as usize * n as usize;
        let MatmulOutput {
            values: mut d,
            ops,
            ..
        } = output;
        let partial_type =
            if ops.rht_factors.is_some() || shape.a_is_quantized() || plan.tiling.is_small_batch_variant() {
                DataType::F32
            } else {
                self.output_data_type
            };
        let mut temp = command_buffer.allocate_scratch(split_k as usize * elem * partial_type.size_in_bytes())?;
        self.encode_tiles(
            shape,
            plan,
            a,
            b,
            MatmulOutput::new(&mut temp, MatmulDOps::none()),
            partial_type,
            command_buffer,
        )?;
        let reduce = self.get_or_create_split_k_reduce(
            command_buffer.context(),
            shape.d_transform,
            partial_type,
            ops.rht_factors.is_some() && split_k == 2,
        )?;
        reduce.encode(
            &temp,
            d.reborrow(),
            ops.bias,
            ops.rht_factors,
            elem as u32,
            split_k,
            ((elem as u32) / 4).div_ceil(256),
            n,
            stride,
            shape.d_transform.contains(GemmDTransform::SCALE).then_some(ops.ab_scale),
            ops.soft_cap,
            command_buffer,
        );
        Ok(())
    }

    fn encode_tiles(
        &self,
        shape: MatmulShape,
        plan: GemmPlan,
        a: MatmulA<impl BufferRef<Metal>>,
        b: MatmulB<Metal, impl BufferRef<Metal>>,
        output: MatmulOutput<'_, Metal, impl BufferMut<Metal>>,
        output_data_type: DataType,
        command_buffer: &mut MetalCommandBufferEncoding,
    ) -> Result<(), MatmulMetalError> {
        let gemm_b_layout = b.weights_layout();
        let Some(weights) = WeightBuffers::new(b) else {
            return Err(MatmulMetalError::UnsupportedLayout {
                path: "Gemm",
            });
        };
        let output_row_stride = output.checked_row_stride(shape.n)?;
        let MatmulOutput {
            values: mut d,
            ops: d_transform,
            ..
        } = output;
        let ab_scale = d_transform.ab_scale;
        let output_bias = d_transform.bias;
        let soft_cap = d_transform.soft_cap;
        let rht_factors = d_transform.rht_factors;
        let output_transform = d_transform.mask();
        let use_mxu = plan.engine == GemmEngine::Mxu;
        if gemm_b_layout == GemmBLayout::MxuTiled && (!use_mxu || !shape.a_is_quantized()) {
            return Err(MatmulMetalError::IncompatibleA {
                path: "Gemm",
                reason: "MxuTiled GEMM B layout requires int8 activations on the MXU",
            });
        }

        if matches!(shape.b, WeightFormat::Affine(q) if q.bits == 2)
            && shape.a_is_quantized()
            && gemm_b_layout != GemmBLayout::MxuTiled
        {
            return Err(MatmulMetalError::IncompatibleA {
                path: "Gemm",
                reason: "2-bit int8 GEMM requires the MxuTiled weight layout",
            });
        }

        let is_affine = shape.is_affine();
        if !is_affine && !matches!(&a, MatmulA::FullPrecision { .. }) {
            return Err(MatmulMetalError::IncompatibleA {
                path: "Gemm",
                reason: "int8 activations require quantized weights",
            });
        }
        let (a_full_precision, a_packed_half, a_int8, a_scales, a_group_sums, a_prologue, a_group_size) = match &a {
            MatmulA::FullPrecision {
                values,
                offset,
            } => (Some(values.subrange(*offset..)), None, None, None, None, GemmAPrologueKind::FullPrecision, None),
            MatmulA::PackedHalf {
                values,
                ..
            } => (None, Some(values.subrange(0..)), None, None, None, GemmAPrologueKind::PackedHalf, None),
            MatmulA::Int8Symmetric {
                values,
                scales: activation_scales,
                group_sums: activation_group_sums,
                quantization,
            } => {
                validate_int8_left_operand(
                    use_mxu,
                    shape,
                    quantization.scale_group_size(),
                    quantization.code_layout(),
                    activation_group_sums.is_some(),
                )?;
                (
                    None,
                    None,
                    Some(*values),
                    Some(*activation_scales),
                    *activation_group_sums,
                    GemmAPrologueKind::Int8Symmetric,
                    Some(quantization.scale_group_size()),
                )
            },
            MatmulA::OpenTrellis {
                ..
            }
            | MatmulA::PairedRows {
                ..
            } => {
                return Err(MatmulMetalError::UnsupportedLayout {
                    path: "Gemm",
                });
            },
        };

        let a_group_sums = a_group_sums.filter(|_| Self::requires_activation_group_sums(&shape));

        let (mut params, alignment) = plan.params(shape, output_row_stride);
        params.ab_scale = ab_scale;
        params.scale_output_stride = weights.scale_strides.output_stride;
        params.scale_group_stride = weights.scale_strides.group_stride;
        params.zero_point_output_stride = weights.zero_point_strides.output_stride;
        params.zero_point_group_stride = weights.zero_point_strides.group_stride;
        let threadgroups_per_row = params.threadgroups_per_row;
        let threadgroups_per_column = params.threadgroups_per_column;
        let (use_morton, group_count_x, group_count_y) = if plan.split_k == 1 && !is_affine && use_mxu {
            let max_dim = threadgroups_per_row.max(threadgroups_per_column);
            let min_dim = threadgroups_per_row.min(threadgroups_per_column);
            let morton_dim = max_dim.next_power_of_two();
            let morton_total = morton_dim.saturating_mul(morton_dim);
            let actual_total = threadgroups_per_row.saturating_mul(threadgroups_per_column);
            if min_dim > 1 && morton_total <= 4_u32.saturating_mul(actual_total) {
                (true, morton_total, 1)
            } else {
                (false, threadgroups_per_row, threadgroups_per_column)
            }
        } else {
            (false, threadgroups_per_row, threadgroups_per_column)
        };
        params.use_morton = use_morton;

        let specialization = GemmSpecialization::from_plan(
            plan,
            shape,
            gemm_b_layout,
            output_transform,
            alignment,
            a_prologue,
            a_group_size,
            weights.row_scaled,
        )?;
        let kernel = self.get_or_create(command_buffer.context(), specialization, output_data_type)?;
        kernel.encode(
            a_full_precision,
            a_packed_half,
            weights.values,
            d.reborrow(),
            weights.scales,
            weights.biases,
            weights.zero_points,
            output_bias,
            rht_factors,
            soft_cap,
            a_int8,
            a_scales,
            a_group_sums,
            from_ref(&params),
            group_count_x,
            group_count_y,
            plan.split_k,
            command_buffer,
        );

        Ok(())
    }
}

fn validate_int8_left_operand(
    use_mxu: bool,
    shape: MatmulShape,
    a_group_size: u32,
    code_layout: Int8CodeLayout,
    has_group_sums: bool,
) -> Result<(), MatmulMetalError> {
    let WeightFormat::Affine(q) = shape.b else {
        return Err(MatmulMetalError::IncompatibleA {
            path: "Gemm",
            reason: "int8 activations require affine weights",
        });
    };
    if Int8CodeLayout::for_right_bits(q.bits) != Some(code_layout) {
        return Err(MatmulMetalError::IncompatibleA {
            path: "Gemm",
            reason: "left code layout is incompatible with the right operand",
        });
    }
    if GemmKernel::requires_activation_group_sums(&shape) && !has_group_sums {
        return Err(MatmulMetalError::IncompatibleA {
            path: "Gemm",
            reason: "quantized correction requires left group sums",
        });
    }
    let group_size = weight_block_k(q);
    let compatible = use_mxu
        && supports_integer_right_operand(q)
        && q.params_layout == QuantParamsLayout::GroupOutput
        && matches!(a_group_size, 32 | 64 | 128)
        && shape.k.is_multiple_of(a_group_size)
        && matches!(group_size, 32 | 64 | 128)
        && shape.k.is_multiple_of(group_size)
        && a_group_size >= group_size;
    if !compatible {
        return Err(MatmulMetalError::IncompatibleA {
            path: "Gemm",
            reason: "symmetric int8 left operands require group-major metadata and supported 32/64/128 groups",
        });
    }
    Ok(())
}

impl GemmPlan {
    pub fn params(
        self,
        shape: MatmulShape,
        output_stride: u32,
    ) -> (GemmParams, GemmAlignment) {
        let (m, n, k) = (shape.m, shape.n, shape.k);
        let tile = self.tiling;
        let (bm, bn) = (tile.block_m(), tile.block_n());
        let (am, an) = if self.split_k == 1
            && self.engine == GemmEngine::Mxu
            && matches!(shape.a, ActivationFormat::Int8(_))
            && tile.simdgroups_k() == 1
        {
            (bm / tile.simdgroups_m(), bn / tile.simdgroups_n())
        } else {
            (bm, bn)
        };
        let step = outer_block_k(shape, self.engine, tile);
        let partition = k / self.split_k;
        let params = GemmParams {
            M: m,
            N: n,
            K: k,
            leading_dimension_a: k,
            leading_dimension_b: shape.b_leading_dimension.unwrap_or(if shape.b_transpose {
                k
            } else {
                n
            }),
            leading_dimension_d: output_stride,
            threadgroups_per_row: n.div_ceil(bn),
            threadgroups_per_column: m.div_ceil(bm),
            aligned_inner_iterations: step.map_or(0, |step| partition / step / tile.simdgroups_k()),
            ..Default::default()
        };
        let alignment = GemmAlignment::new(
            m.is_multiple_of(am),
            n.is_multiple_of(an),
            self.split_k > 1 || k.is_multiple_of(tile.block_k()),
        );
        (params, alignment)
    }
}
