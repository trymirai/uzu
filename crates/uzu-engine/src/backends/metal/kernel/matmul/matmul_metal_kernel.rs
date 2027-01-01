use crate::{
    backends::{
        common::{
            Backend, BufferMut, BufferRef, CommandBufferEncoding,
            kernel::{
                ActivationQuantization,
                activation_transform::ACTIVATION_SCALE_GROUP_SIZE,
                matmul::{
                    ActivationFormat, AffineFormat, Int8CodeLayout, MatmulArguments, MatmulKernel, MatmulShape,
                    QuantParamsLayout, TrellisLayout, WeightFormat,
                },
            },
        },
        metal::{
            Metal,
            command_buffer::MetalCommandBufferEncoding,
            context::MetalContext,
            error::MetalError,
            gpu_types::gemm::{GemmBLayout, GemmTiling},
            kernel::matmul::{
                GemmKernel, MatmulMetalError,
                gemm::{GemmEngine, GemmPlan, small_batch_format, small_m_weights},
                gemv::{GemvKernel, GemvSpecialization, GemvTile},
                has_affine_kernels, layout,
                matmul_dispatch::MatmulDispatch,
                weight_block_k,
            },
        },
    },
    data_type::DataType,
};

pub struct MatmulMetalKernel {
    gemv: GemvKernel,
    pub gemm: GemmKernel,
    weights_data_type: DataType,
    input_data_type: DataType,
    output_data_type: DataType,
}

pub fn supports_integer_right_operand(q: AffineFormat) -> bool {
    matches!((q.bits, q.signed_codes), (2, false) | (4, _) | (8, true))
}

impl MatmulMetalKernel {
    pub fn is_all_bf16(&self) -> bool {
        [self.weights_data_type, self.input_data_type, self.output_data_type] == [DataType::BF16; 3]
    }

    fn prefer_gemm_over_gemv(
        &self,
        shape: MatmulShape,
        plan: GemmPlan,
    ) -> bool {
        // F32 is compiled for GEMV only.
        if shape.gathered || plan.engine != GemmEngine::Mxu || self.weights_data_type == DataType::F32 {
            return false;
        }
        let small_dense_output = matches!(shape.b, WeightFormat::FullPrecision) && shape.m <= 8 && shape.n <= 256;
        if small_dense_output {
            return false;
        }
        if shape.m == 5 && self.is_all_bf16() {
            return false;
        }
        match shape.m {
            0..=3 => return false,
            4 => {
                let small_enough_for_mxu = shape.n <= 6144 && shape.k <= 9728;
                let k_dominates = shape.k > 3_u32.saturating_mul(shape.n);
                if !(small_enough_for_mxu || k_dominates) {
                    return false;
                }
            },
            _ => {},
        }
        matches!(
            plan.tiling,
            GemmTiling::Tile16x32x256_Simdgroups1x1
                | GemmTiling::Tile16x32x256_Simdgroups1x1x4
                | GemmTiling::Tile16x128x256_Simdgroups1x4
        )
    }

    pub(super) fn select_dispatch(
        &self,
        shape: &MatmulShape,
        gemm_b_layout: GemmBLayout,
        context: &MetalContext,
    ) -> MatmulDispatch {
        let problem = self.gemm.problem(*shape, context);
        // Small M, one rule for every chip: batched GEMV for M=2..3 (M=2..4 with MXU), the register GEMM above that.
        if let WeightFormat::Affine(q) = shape.b
            && self.is_all_bf16()
            && small_m_weights(q).is_some()
        {
            if !context.supports_mxu
                && let Some(plan) = problem.small_batch_plan(gemm_b_layout)
            {
                return MatmulDispatch::Gemm(plan);
            }
            let tile = match (context.supports_mxu, shape.m) {
                (_, 2..=8) if q.bits == 2 => None,
                (false, 2..=8) => Some(GemvTile::quantized_output_tile(4, 32, shape.m.min(4), 8, 1)),
                (true, 2..=4) => Some(GemvTile::quantized_output_tile(2, 16, shape.m, 8, 1)),
                _ => None,
            };
            if let Some(gemv) = tile.and_then(|tile| GemvSpecialization::select_tile(shape, gemm_b_layout, tile)) {
                return MatmulDispatch::Gemv(gemv);
            }
        }
        let gemv = GemvSpecialization::select_shape(
            shape,
            gemm_b_layout,
            self.weights_data_type,
            self.input_data_type,
            self.output_data_type,
            context.gpu_core_count,
        );
        let plan = problem.select_plan();
        match gemv {
            Some(gemv) if !self.prefer_gemm_over_gemv(*shape, plan) => MatmulDispatch::Gemv(gemv),
            _ => MatmulDispatch::Gemm(plan),
        }
    }
}

impl MatmulKernel<Metal> for MatmulMetalKernel {
    type Error = MatmulMetalError;
    type WeightsLayout = GemmBLayout;

    fn new(
        _context: &MetalContext,
        weights_data_type: DataType,
        input_data_type: DataType,
        output_data_type: DataType,
    ) -> Result<Self, Self::Error> {
        for data_type in [weights_data_type, input_data_type, output_data_type] {
            if !matches!(data_type, DataType::BF16 | DataType::F32) {
                return Err(MatmulMetalError::UnsupportedDataType(data_type));
            }
        }

        let gemm = GemmKernel::new(weights_data_type, input_data_type, output_data_type);
        let gemv = GemvKernel::new(weights_data_type, input_data_type, output_data_type);

        Ok(Self {
            gemv,
            gemm,
            weights_data_type,
            input_data_type,
            output_data_type,
        })
    }

    fn supports_weights(
        &self,
        weights: WeightFormat,
        input_dim: u32,
    ) -> bool {
        match weights {
            WeightFormat::Affine(q) => has_affine_kernels(q, input_dim),
            WeightFormat::FullPrecision | WeightFormat::Trellis(_) => true,
        }
    }

    fn select_activation_quantization(
        &self,
        shape: &MatmulShape,
        context: &MetalContext,
    ) -> Option<ActivationQuantization> {
        if !context.supports_mxu
            || self.input_data_type != DataType::BF16
            || self.output_data_type != DataType::BF16
            || !shape.b_transpose
            || shape.b_leading_dimension.is_some()
        {
            return None;
        }
        if let WeightFormat::Trellis(TrellisLayout::TailBiting(_)) = shape.b {
            return ActivationQuantization::per_row(shape.k);
        }
        let WeightFormat::Affine(q) = shape.b else {
            return None;
        };
        let weight_group_size = weight_block_k(q);
        let emit_group_sums = GemmKernel::requires_activation_group_sums(shape);
        let code_layout = Int8CodeLayout::for_right_bits(q.bits)?;
        let quantization =
            ActivationQuantization::new(ACTIVATION_SCALE_GROUP_SIZE, weight_group_size, emit_group_sums, code_layout)?;
        if q.params_layout != QuantParamsLayout::GroupOutput
            || !supports_integer_right_operand(q)
            || !shape.k.is_multiple_of(ACTIVATION_SCALE_GROUP_SIZE)
            || !shape.k.is_multiple_of(weight_group_size)
            || !shape.n.is_multiple_of(32)
            || layout::mxu_tiled_words_per_thread(shape.k, q.bits).is_none()
        {
            return None;
        }

        Some(quantization)
    }

    /// Load-time: the activation format this linear prepares once (Int8 on MXU, PackedHalf for the small-batch W4
    /// GEMM, else Bf16). `select_activation_format` decides per batch size whether it is used.
    fn activation_preparation(
        &self,
        shape: &MatmulShape,
        weights_layout: GemmBLayout,
        context: &MetalContext,
    ) -> ActivationFormat {
        if let Some(quantization) = self.select_activation_quantization(shape, context) {
            return ActivationFormat::Int8(quantization);
        }
        if !context.supports_mxu
            && self.is_all_bf16()
            && shape.b_transpose
            && matches!(shape.b, WeightFormat::Trellis(TrellisLayout::TailBiting(_)))
        {
            return ActivationFormat::PairedRows;
        }
        match small_batch_format(*shape, weights_layout) {
            Some((format, _))
                if !context.supports_mxu
                    && matches!(shape.b, WeightFormat::Affine(q) if q.params_layout == QuantParamsLayout::GroupOutput)
                    && self.is_all_bf16() =>
            {
                format
            },
            _ => ActivationFormat::Bf16,
        }
    }

    /// Encode-time: `prepared` when this batch size has a kernel for it, else Bf16 (GEMV keeps Bf16 input).
    fn select_activation_format(
        &self,
        bf16_shape: &MatmulShape,
        weights_layout: GemmBLayout,
        prepared: ActivationFormat,
        context: &MetalContext,
    ) -> ActivationFormat {
        if prepared == ActivationFormat::PairedRows || matches!(prepared, ActivationFormat::Int8(q) if q.is_per_row()) {
            return if bf16_shape.m > 1 && !bf16_shape.gathered {
                prepared
            } else {
                ActivationFormat::Bf16
            };
        }
        let WeightFormat::Affine(q) = bf16_shape.b else {
            return ActivationFormat::Bf16;
        };
        let dispatch = |shape: &MatmulShape| self.select_dispatch(shape, weights_layout, context);
        let usable = match prepared {
            ActivationFormat::PackedHalf {
                ..
            } => matches!(
                dispatch(&MatmulShape { a: prepared, ..*bf16_shape }),
                MatmulDispatch::Gemm(plan) if plan.tiling.is_small_batch_variant()
            ),
            ActivationFormat::Int8(_) => match dispatch(bf16_shape) {
                MatmulDispatch::Gemm(_) => true,
                MatmulDispatch::Gemv(gemv) => {
                    let batch_rows = bf16_shape.m;
                    let output_rows_for_one_tile_per_core =
                        GemmTiling::Tile16x32x256_Simdgroups1x1.block_n() * context.gpu_core_count;
                    let batch_favors_w4_gemm = matches!(batch_rows, 3 | 4) || (batch_rows == 2 && q.group_size >= 64);
                    let deep_k_favors_w4_gemm =
                        bf16_shape.k >= 8192 && bf16_shape.n < output_rows_for_one_tile_per_core / 2;
                    let prefer_w4_gemm =
                        q.bits == 4 && !bf16_shape.gathered && (batch_favors_w4_gemm || deep_k_favors_w4_gemm);
                    let gemv_reloads_weights = gemv.input_row_tile() < batch_rows;
                    let batch_favors_wide_gemm = batch_rows >= 3 && q.bits != 2;
                    prefer_w4_gemm
                        || (bf16_shape.n >= output_rows_for_one_tile_per_core
                            && (batch_favors_wide_gemm || gemv_reloads_weights))
                },
            },
            _ => false,
        };
        if usable {
            prepared
        } else {
            ActivationFormat::Bf16
        }
    }

    fn optimize_weights_layout(
        &self,
        a8_shape: &MatmulShape,
        weights: &mut <Metal as Backend>::GlobalGpuBuffer,
        context: &MetalContext,
    ) -> Result<(GemmBLayout, bool), MetalError> {
        layout::prepare(self, a8_shape, weights, context)
    }

    fn encode(
        &self,
        mut arguments: MatmulArguments<
            '_,
            Metal,
            impl BufferRef<Metal>,
            impl BufferRef<Metal>,
            impl BufferMut<Metal>,
            impl BufferRef<Metal>,
        >,
        command_buffer: &mut MetalCommandBufferEncoding,
    ) -> Result<(), Self::Error> {
        let shape = MatmulShape::from_arguments(&arguments);
        let dispatch = self.select_dispatch(&shape, arguments.b.weights_layout(), command_buffer.context());
        // Stacked projections write their columns into one output: without this they would wait for each other.
        let element = self.output_data_type.size_in_bytes();
        let rows = command_buffer.row_writes(
            arguments.output.values.reborrow(),
            shape.n as usize * element,
            arguments.output.row_stride.unwrap_or(shape.n) as usize * element,
        );
        command_buffer.with_row_writes(rows, |command_buffer| match dispatch {
            MatmulDispatch::Gemv(gemv) => self.gemv.encode(arguments, gemv, command_buffer),
            MatmulDispatch::Gemm(plan) => self.gemm.encode_plan(arguments, plan, command_buffer),
        })
    }
}
