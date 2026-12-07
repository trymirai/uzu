use crate::{
    backends::{
        common::{
            Backend, BufferMut, BufferRef, CommandBufferEncoding,
            gpu_types::gemm::GemmDTransform,
            kernel::{
                ActivationQuantization,
                activation_transform::ACTIVATION_SCALE_GROUP_SIZE,
                matmul::{
                    ActivationFormat, Int8CodeLayout, MatmulA, MatmulArguments, MatmulB, MatmulKernel, MatmulShape,
                    MhcReaderUpMixArguments, QuantParamsLayout, QuantizedCorrection, supports_mhc_reader_up_mix_rows,
                    supports_mhc_reader_up_mix_tail_rows,
                },
            },
        },
        metal::{
            Metal,
            command_buffer::MetalCommandBufferEncoding,
            context::MetalContext,
            error::MetalError,
            gpu_types::{
                gemm::{GemmBLayout, GemmTiling},
                matmul::GemmParams,
            },
            kernel::{
                MhcReaderUpMixH0MetalKernel, MhcReaderUpMixH0TailMetalKernel, MhcReaderUpMixMetalKernel,
                MhcReaderUpMixTailMetalKernel,
                matmul::{
                    GemmKernel, MatmulMetalError,
                    gemm::{self, GemmPlan, GemmProblem, small_batch_format, small_m_weights},
                    gemv::{GemvKernel, GemvSpecialization, GemvTile},
                    layout,
                    matmul_dispatch::MatmulDispatch,
                    matmul_output_work::MatmulOutputWork,
                    weight_block_k,
                },
            },
        },
    },
    data_type::DataType,
};

pub struct MatmulMetalKernel {
    gemv: GemvKernel,
    pub gemm: GemmKernel,
    output_work: MatmulOutputWork,
    weights_data_type: DataType,
    input_data_type: DataType,
    output_data_type: DataType,
    mhc_reader_up_mix: Option<MhcReaderUpMixMetalKernel>,
    mhc_reader_up_mix_h0: Option<MhcReaderUpMixH0MetalKernel>,
    mhc_reader_up_mix_tail: Option<MhcReaderUpMixTailMetalKernel>,
    mhc_reader_up_mix_h0_tail: Option<MhcReaderUpMixH0TailMetalKernel>,
}

const MHC_READER_UP_MIX_MODEL_DIM: u32 = 2048;

pub fn supports_integer_right_operand(shape: &MatmulShape) -> bool {
    matches!((shape.b_bits, shape.signed_codes), (Some(2), false) | (Some(4), _) | (Some(8), true))
}

impl MatmulMetalKernel {
    pub fn is_all_bf16(&self) -> bool {
        all_bf16(self.weights_data_type, self.input_data_type, self.output_data_type)
    }

    fn prefer_gemm_over_gemv(
        shape: MatmulShape,
        plan: GemmPlan,
        weights_data_type: DataType,
        input_data_type: DataType,
        output_data_type: DataType,
    ) -> bool {
        // F32 is compiled for GEMV only.
        if shape.gathered || plan.engine != gemm::GemmEngine::Mxu || weights_data_type == DataType::F32 {
            return false;
        }
        let small_dense_output = !shape.is_quant() && shape.m <= 8 && shape.n <= 256;
        if small_dense_output {
            return false;
        }
        if shape.m == 5
            && (weights_data_type, input_data_type, output_data_type)
                == (DataType::BF16, DataType::BF16, DataType::BF16)
        {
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

    pub fn choose_dispatch(
        shape: &MatmulShape,
        gemm_b_layout: GemmBLayout,
        gpu_core_count: u32,
        supports_mxu: bool,
        weights_data_type: DataType,
        input_data_type: DataType,
        output_data_type: DataType,
    ) -> MatmulDispatch {
        let problem = GemmProblem::new(*shape, weights_data_type, output_data_type, supports_mxu, gpu_core_count);
        if shape.b_is_trellis {
            return MatmulDispatch::Gemm(problem.select_plan());
        }
        // Small M, one rule for every chip: batched GEMV for M=2..3 (M=2..4 with MXU), the register GEMM above that.
        if all_bf16(weights_data_type, input_data_type, output_data_type) && small_m_weights(shape).is_some() {
            if !supports_mxu && let Some(plan) = problem.small_batch_plan(gemm_b_layout) {
                return MatmulDispatch::Gemm(plan);
            }
            let tile = match (supports_mxu, shape.m) {
                (_, 2..=8) if shape.b_bits == Some(2) => None,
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
            weights_data_type,
            input_data_type,
            output_data_type,
            gpu_core_count,
        );
        let plan = problem.select_plan();
        match gemv {
            None => MatmulDispatch::Gemm(plan),
            Some(_)
                if Self::prefer_gemm_over_gemv(*shape, plan, weights_data_type, input_data_type, output_data_type) =>
            {
                MatmulDispatch::Gemm(plan)
            },
            Some(gemv) => MatmulDispatch::Gemv(gemv),
        }
    }

    fn select_dispatch(
        &self,
        shape: &MatmulShape,
        gemm_b_layout: GemmBLayout,
        context: &MetalContext,
    ) -> MatmulDispatch {
        Self::choose_dispatch(
            shape,
            gemm_b_layout,
            context.gpu_core_count,
            context.supports_mxu,
            self.weights_data_type,
            self.input_data_type,
            self.output_data_type,
        )
    }
}

fn all_bf16(
    weights_data_type: DataType,
    input_data_type: DataType,
    output_data_type: DataType,
) -> bool {
    (weights_data_type, input_data_type, output_data_type) == (DataType::BF16, DataType::BF16, DataType::BF16)
}

impl MatmulKernel for MatmulMetalKernel {
    type Backend = Metal;
    type Error = MatmulMetalError;
    type WeightsLayout = GemmBLayout;

    fn new(
        context: &MetalContext,
        weights_data_type: DataType,
        input_data_type: DataType,
        output_data_type: DataType,
    ) -> Result<Self, Self::Error> {
        for data_type in [weights_data_type, input_data_type, output_data_type] {
            if !matches!(data_type, DataType::BF16 | DataType::F32) {
                return Err(MatmulMetalError::UnsupportedDataType(data_type));
            }
        }

        let output_work = MatmulOutputWork::new(context, weights_data_type, output_data_type)?;
        let gemm = GemmKernel::new(weights_data_type, input_data_type, output_data_type);
        let gemv = GemvKernel::new(weights_data_type, input_data_type, output_data_type);

        Ok(Self {
            gemv,
            gemm,
            output_work,
            weights_data_type,
            input_data_type,
            output_data_type,
            mhc_reader_up_mix: None,
            mhc_reader_up_mix_h0: None,
            mhc_reader_up_mix_tail: None,
            mhc_reader_up_mix_h0_tail: None,
        })
    }

    fn select_activation_quantization(
        &self,
        shape: &MatmulShape,
        context: &MetalContext,
    ) -> Option<ActivationQuantization> {
        let weight_group_size = weight_block_k(shape.b_bits, shape.b_group_size)?;
        let emit_group_sums = GemmKernel::requires_activation_group_sums(shape);
        let code_layout = shape.b_bits.and_then(Int8CodeLayout::for_right_bits)?;
        let quantization =
            ActivationQuantization::new(ACTIVATION_SCALE_GROUP_SIZE, weight_group_size, emit_group_sums, code_layout)?;
        if !context.supports_mxu
            || self.input_data_type != DataType::BF16
            || self.output_data_type != DataType::BF16
            || !shape.is_quant()
            || shape.params_layout != Some(QuantParamsLayout::GroupOutput)
            || !supports_integer_right_operand(shape)
            || !shape.b_transpose
            || shape.b_leading_dimension.is_some()
            || !shape.k.is_multiple_of(ACTIVATION_SCALE_GROUP_SIZE)
            || !shape.k.is_multiple_of(weight_group_size)
            || !shape.n.is_multiple_of(32)
            || shape.b_bits.and_then(|bits| layout::mxu_tiled_words_per_thread(shape.k, bits)).is_none()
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
        match small_batch_format(*shape, weights_layout) {
            Some((format, _))
                if !context.supports_mxu
                    && shape.params_layout == Some(QuantParamsLayout::GroupOutput)
                    && all_bf16(self.weights_data_type, self.input_data_type, self.output_data_type) =>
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
                    let weight_bits = bf16_shape.b_bits;
                    let output_rows_for_one_tile_per_core =
                        GemmTiling::Tile16x32x256_Simdgroups1x1.block_n() * context.gpu_core_count;
                    let batch_favors_w4_gemm = matches!(batch_rows, 3 | 4)
                        || (batch_rows == 2 && bf16_shape.b_group_size.is_some_and(|group_size| group_size >= 64));
                    let deep_k_favors_w4_gemm =
                        bf16_shape.k >= 8192 && bf16_shape.n < output_rows_for_one_tile_per_core / 2;
                    let prefer_w4_gemm = weight_bits == Some(4)
                        && !bf16_shape.gathered
                        && (batch_favors_w4_gemm || deep_k_favors_w4_gemm);
                    let gemv_reloads_weights = gemv.input_row_tile() < batch_rows;
                    let batch_favors_wide_gemm = batch_rows >= 3 && weight_bits != Some(2);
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
        &mut self,
        arguments: MatmulArguments<
            '_,
            Metal,
            impl BufferRef<Backend = Metal>,
            impl BufferRef<Backend = Metal>,
            impl BufferMut<Backend = Metal>,
            impl BufferRef<Backend = Metal>,
        >,
        command_buffer: &mut MetalCommandBufferEncoding,
    ) -> Result<(), Self::Error> {
        let shape = MatmulShape::from_arguments(&arguments);
        let plan = match self.select_dispatch(&shape, arguments.b.weights_layout(), command_buffer.context()) {
            MatmulDispatch::Gemv(gemv) => {
                return self.gemv.encode(arguments, gemv, &self.output_work, command_buffer);
            },
            MatmulDispatch::Gemm(plan) => plan,
        };

        self.gemm.encode_plan(arguments, plan, &self.output_work, command_buffer)
    }

    fn encode_mhc_reader_up_mix(
        &mut self,
        arguments: MhcReaderUpMixArguments<
            '_,
            Metal,
            impl BufferRef<Backend = Metal>,
            impl BufferRef<Backend = Metal>,
            impl BufferRef<Backend = Metal>,
            impl BufferRef<Backend = Metal>,
        >,
        command_buffer: &mut MetalCommandBufferEncoding,
    ) -> Result<Option<<Metal as Backend>::ScratchBuffer>, Self::Error> {
        let MhcReaderUpMixArguments {
            a,
            b,
            d_ops,
            normalized_streams,
            mix_rht_factors,
            m,
            n,
            k,
        } = arguments;
        let bounded_tail = supports_mhc_reader_up_mix_tail_rows(m);
        if (self.weights_data_type, self.input_data_type, self.output_data_type)
            != (DataType::BF16, DataType::BF16, DataType::BF16)
            || !command_buffer.context().supports_mxu
            || !supports_mhc_reader_up_mix_rows(m)
            || n != 8192
            || k != 256
            || d_ops.mask() != GemmDTransform::RHT
        {
            return Ok(None);
        }
        let Some(up_rht_factors) = d_ops.rht_factors else {
            return Ok(None);
        };
        let MatmulB::Quantized(quantized) = b else {
            return Ok(None);
        };
        if quantized.bits() != 8
            || quantized.group_size != 64
            || !quantized.signed_codes
            || !matches!(&quantized.correction, QuantizedCorrection::Symmetric)
            || quantized.params.layout() != QuantParamsLayout::GroupOutput
            || quantized.weights_layout != GemmBLayout::MxuTiled
        {
            return Ok(None);
        }
        let MatmulA::Int8Symmetric {
            values: a_int8,
            scales: a_scales,
            group_sums: None,
            quantization: a_quantization,
        } = a
        else {
            return Ok(None);
        };
        if a_quantization.scale_group_size() != 128
            || a_quantization.sum_group_size().is_some()
            || a_quantization.code_layout() != Int8CodeLayout::Sequential
        {
            return Ok(None);
        }

        let params = [GemmParams {
            M: m,
            N: n,
            K: k,
            leading_dimension_a: k,
            leading_dimension_b: k,
            scale_output_stride: 1,
            scale_group_stride: n,
            zero_point_output_stride: 0,
            zero_point_group_stride: 0,
            leading_dimension_d: n,
            threadgroups_per_column: m / 64,
            threadgroups_per_row: n / 64,
            aligned_inner_iterations: k / 64,
            use_morton: false,
            ab_scale: 1.0,
        }];
        let row_tiles = m.div_ceil(32);
        let mut output =
            command_buffer.allocate_scratch_for_shape(&[m, MHC_READER_UP_MIX_MODEL_DIM], self.output_data_type)?;
        if let Some(mix_rht_factors) = mix_rht_factors {
            if bounded_tail {
                if self.mhc_reader_up_mix_tail.is_none() {
                    self.mhc_reader_up_mix_tail = Some(MhcReaderUpMixTailMetalKernel::new(command_buffer.context())?);
                }
                self.mhc_reader_up_mix_tail.as_ref().unwrap().encode(
                    quantized.codes,
                    quantized.scales,
                    quantized.signed_codes,
                    a_int8,
                    a_scales,
                    up_rht_factors,
                    normalized_streams,
                    mix_rht_factors,
                    &mut output,
                    &params,
                    MHC_READER_UP_MIX_MODEL_DIM / 32,
                    row_tiles,
                    command_buffer,
                );
            } else {
                if self.mhc_reader_up_mix.is_none() {
                    self.mhc_reader_up_mix = Some(MhcReaderUpMixMetalKernel::new(command_buffer.context())?);
                }
                self.mhc_reader_up_mix.as_ref().unwrap().encode(
                    quantized.codes,
                    quantized.scales,
                    quantized.signed_codes,
                    a_int8,
                    a_scales,
                    up_rht_factors,
                    normalized_streams,
                    mix_rht_factors,
                    &mut output,
                    &params,
                    MHC_READER_UP_MIX_MODEL_DIM / 32,
                    row_tiles,
                    command_buffer,
                );
            }
        } else {
            if bounded_tail {
                if self.mhc_reader_up_mix_h0_tail.is_none() {
                    self.mhc_reader_up_mix_h0_tail =
                        Some(MhcReaderUpMixH0TailMetalKernel::new(command_buffer.context())?);
                }
                self.mhc_reader_up_mix_h0_tail.as_ref().unwrap().encode(
                    quantized.codes,
                    quantized.scales,
                    quantized.signed_codes,
                    a_int8,
                    a_scales,
                    up_rht_factors,
                    normalized_streams,
                    &mut output,
                    &params,
                    MHC_READER_UP_MIX_MODEL_DIM / 32,
                    row_tiles,
                    command_buffer,
                );
            } else {
                if self.mhc_reader_up_mix_h0.is_none() {
                    self.mhc_reader_up_mix_h0 = Some(MhcReaderUpMixH0MetalKernel::new(command_buffer.context())?);
                }
                self.mhc_reader_up_mix_h0.as_ref().unwrap().encode(
                    quantized.codes,
                    quantized.scales,
                    quantized.signed_codes,
                    a_int8,
                    a_scales,
                    up_rht_factors,
                    normalized_streams,
                    &mut output,
                    &params,
                    MHC_READER_UP_MIX_MODEL_DIM / 32,
                    row_tiles,
                    command_buffer,
                );
            }
        }
        Ok(Some(output))
    }
}

#[cfg(test)]
impl MatmulMetalKernel {
    pub fn encode_with_gemm_engine(
        &mut self,
        arguments: MatmulArguments<
            '_,
            Metal,
            impl BufferRef<Backend = Metal>,
            impl BufferRef<Backend = Metal>,
            impl BufferMut<Backend = Metal>,
            impl BufferRef<Backend = Metal>,
        >,
        engine: gemm::GemmEngine,
        command_buffer: &mut MetalCommandBufferEncoding,
    ) -> Result<(), MatmulMetalError> {
        let shape = MatmulShape::from_arguments(&arguments);
        let plan = self.gemm.select_plan_for_engine(&shape, engine, command_buffer.context())?;
        self.gemm.encode_plan(arguments, plan, &self.output_work, command_buffer)
    }
}
