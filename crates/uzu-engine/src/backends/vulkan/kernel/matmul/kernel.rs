use std::sync::{Arc, OnceLock};

use crate::{
    backends::{
        common::{
            Backend, BufferMut, BufferRef, CommandBufferEncoding, CommandBufferExecutable, Context, Subbuffer,
            gpu_types::{
                gemm::{GemmBPrologueKind, GemmDTransform},
                hadamard_order::HADAMARD_TRANSFORM_BLOCK_SIZE,
                quantization::QuantizationMode,
                trellis_open::OpenTrellisCodebook,
                trellis_tail_biting::TailBitingParams,
            },
            kernel::{
                ActivationQuantization, ActivationTransform,
                activation_transform::ACTIVATION_SCALE_GROUP_SIZE,
                kernel_cache::{KernelCache, get_or_try_init},
                matmul::{
                    ActivationFormat, MatmulA, MatmulArguments, MatmulB, MatmulKernel, MatmulShape, QuantParamsStrides,
                    TrellisEncoding, TrellisLayout, WeightFormat,
                },
            },
        },
        vulkan::{
            Error, VkBuffer, VkCommandBufferEncoding, VkContext, VkDeviceCapabilities, VkKernelError, Vulkan,
            gpu_types::gemm::{GemmArgs, GemmBLayout},
            kernel::{
                ActivationQuantizeVulkanKernel, GemmFlipSignInPlaceVulkanKernel, GemmFp16QcomVulkanKernel,
                GemmInt8QcomVulkanKernel, GemmInt8VulkanKernel, GemmPrepareBLayout64VulkanKernel,
                GemmPrepareBLayoutVulkanKernel, GemmPrepareFp16BLayout64VulkanKernel, GemmTensorVulkanKernel,
                GemmVulkanKernel, GemvFp16QcomVulkanKernel, GemvInt8QcomVulkanKernel, GemvInt8VulkanKernel,
                GemvVulkanKernel, matmul::VkMatmulPlan,
            },
        },
    },
    data_type::DataType,
};

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct Specialization {
    plan: VkMatmulPlan,
    variant: u32,
    has_scale: bool,
    has_bias: bool,
    has_soft_cap: bool,
    has_rht: bool,
    gathered: bool,
    b_prologue: GemmBPrologueKind,
    quantization_mode: QuantizationMode,
    signed_codes: bool,
    group_size: u32,
    b_layout: GemmBLayout,
    trellis: Option<TrellisLayout>,
}

struct WeightOperands<'a> {
    values: Subbuffer<'a, Arc<VkBuffer>, false>,
    scales: Option<Subbuffer<'a, Arc<VkBuffer>, false>>,
    biases: Option<Subbuffer<'a, Arc<VkBuffer>, false>>,
    zero_points: Option<Subbuffer<'a, Arc<VkBuffer>, false>>,
    scale_strides: QuantParamsStrides,
    zero_point_strides: QuantParamsStrides,
    b_prologue: GemmBPrologueKind,
    quantization_mode: QuantizationMode,
    signed_codes: bool,
    group_size: u32,
    trellis_row_scales: Option<Subbuffer<'a, Arc<VkBuffer>, false>>,
    trellis: Option<TrellisLayout>,
    open: Option<(OpenTrellisCodebook, u32)>,
    tail_params: Option<TailBitingParams>,
}

impl<'a> WeightOperands<'a> {
    fn plain(values: Subbuffer<'a, Arc<VkBuffer>, false>) -> Self {
        Self {
            values,
            scales: None,
            biases: None,
            zero_points: None,
            scale_strides: Default::default(),
            zero_point_strides: Default::default(),
            b_prologue: GemmBPrologueKind::FullPrecision,
            quantization_mode: QuantizationMode::U8,
            signed_codes: false,
            group_size: 0,
            trellis_row_scales: None,
            trellis: None,
            open: None,
            tail_params: None,
        }
    }
}

enum CachedKernel {
    Gemv(GemvVulkanKernel),
    Gemm(GemmVulkanKernel),
    GemmTensor(GemmTensorVulkanKernel),
    GemvInt8(GemvInt8VulkanKernel),
    GemvInt8Qcom(GemvInt8QcomVulkanKernel),
    GemvFp16Qcom(GemvFp16QcomVulkanKernel),
    GemmInt8(GemmInt8VulkanKernel),
    GemmInt8Qcom(GemmInt8QcomVulkanKernel),
    GemmFp16Qcom(GemmFp16QcomVulkanKernel),
}

impl CachedKernel {
    fn new(
        context: &VkContext,
        [weights_type, input_type, output_type]: [DataType; 3],
        capabilities: VkDeviceCapabilities,
        key: Specialization,
    ) -> Result<Self, Error> {
        let (open_trellis, vw, tb, rc) = match key.trellis {
            Some(TrellisLayout::Open(t)) => (true, t.vector_width, t.transition_bits, t.restart_columns.unwrap_or(0)),
            _ => (false, 0, 0, 0),
        };
        let (tail_biting, coarse_bits, fine_bits) = match key.trellis {
            Some(TrellisLayout::TailBiting(t)) => (true, t.coarse_bits, t.fine_bits),
            _ => (false, 0, 0),
        };
        Ok(match key.plan {
            VkMatmulPlan::Gemv(tile) => Self::Gemv(GemvVulkanKernel::new(
                context,
                input_type,
                weights_type,
                output_type,
                tile.input_row_tile,
                tile.results_per_simdgroup,
                tail_biting,
                key.has_scale,
                key.has_bias,
                key.has_soft_cap,
                key.gathered,
                key.b_prologue,
                key.quantization_mode,
                key.signed_codes,
                key.group_size,
                coarse_bits,
                fine_bits,
                tile.num_simdgroups,
                tile.group_lanes,
                tile.input_aligned,
                tile.full_tile,
                key.b_layout,
            )?),
            VkMatmulPlan::GemmTensor(tiling) => Self::GemmTensor(GemmTensorVulkanKernel::new(
                context,
                weights_type,
                output_type,
                !capabilities.contains(VkDeviceCapabilities::BF16_TENSOR_CORES),
                key.has_scale,
                key.has_bias,
                key.has_soft_cap,
                key.b_prologue,
                key.quantization_mode,
                key.signed_codes,
                key.group_size,
                tiling,
                tiling.simdgroups(),
                tiling.tensor_staging(),
            )?),
            VkMatmulPlan::Gemm(tiling) => Self::Gemm(GemmVulkanKernel::new(
                context,
                input_type,
                weights_type,
                output_type,
                tail_biting,
                key.has_scale,
                key.has_bias,
                key.has_soft_cap,
                key.b_prologue,
                key.quantization_mode,
                key.signed_codes,
                key.group_size,
                coarse_bits,
                fine_bits,
                tiling,
                key.variant,
                tiling.simdgroups(),
                tiling.scalar_staging(true, input_type.size_in_bytes() as u32),
                tiling.scalar_staging(false, weights_type.size_in_bytes() as u32),
            )?),
            VkMatmulPlan::GemvInt8 {
                rows,
                input_rows,
            } => Self::GemvInt8(GemvInt8VulkanKernel::new(
                context,
                weights_type,
                output_type,
                open_trellis,
                key.has_scale,
                key.has_bias,
                key.has_soft_cap,
                key.b_prologue,
                key.quantization_mode,
                key.signed_codes,
                key.group_size,
                rows,
                input_rows,
                key.b_layout,
                capabilities.contains(VkDeviceCapabilities::UNSIGNED_DOT_PRODUCT),
                key.gathered,
                key.has_rht,
                vw,
                tb,
                rc,
            )?),
            VkMatmulPlan::GemvInt8Qcom {
                input_rows,
            } => Self::GemvInt8Qcom(GemvInt8QcomVulkanKernel::new(
                context,
                weights_type,
                output_type,
                open_trellis,
                key.has_scale,
                key.has_bias,
                key.has_soft_cap,
                key.b_prologue,
                key.quantization_mode,
                key.signed_codes,
                key.group_size,
                input_rows,
                key.b_layout,
                key.gathered,
                key.has_rht,
                vw,
                tb,
                rc,
            )?),
            VkMatmulPlan::GemvFp16Qcom {
                input_rows,
            } => Self::GemvFp16Qcom(GemvFp16QcomVulkanKernel::new(
                context,
                key.has_scale,
                key.has_bias,
                key.has_soft_cap,
                input_rows,
                key.b_layout,
                key.gathered,
            )?),
            VkMatmulPlan::GemmInt8 {
                element_fold,
                row_block,
                simdgroups,
                stage_depth,
                prefetch,
                splits,
                k_slices,
            } => {
                let mode = if element_fold {
                    2
                } else if capabilities.contains(VkDeviceCapabilities::INT8_TENSOR_CORES_K32) {
                    0
                } else {
                    1
                };
                Self::GemmInt8(GemmInt8VulkanKernel::new(
                    context,
                    weights_type,
                    output_type,
                    open_trellis,
                    mode,
                    key.has_scale,
                    key.has_bias,
                    key.has_soft_cap,
                    key.b_prologue,
                    key.quantization_mode,
                    key.signed_codes,
                    key.group_size,
                    row_block,
                    key.plan.int8_shared_words(),
                    key.variant,
                    splits,
                    key.b_layout,
                    simdgroups,
                    key.has_rht,
                    stage_depth,
                    prefetch,
                    k_slices,
                    vw,
                    tb,
                    rc,
                )?)
            },
            VkMatmulPlan::GemmInt8Qcom {
                row_block,
                subgroups,
                splits,
            } => Self::GemmInt8Qcom(GemmInt8QcomVulkanKernel::new(
                context,
                weights_type,
                output_type,
                open_trellis,
                key.has_scale,
                key.has_bias,
                key.has_soft_cap,
                key.b_prologue,
                key.quantization_mode,
                key.signed_codes,
                key.group_size,
                row_block,
                subgroups,
                key.variant,
                splits,
                key.b_layout,
                key.has_rht,
                vw,
                tb,
                rc,
            )?),
            VkMatmulPlan::GemmFpQcom {
                row_block,
                subgroups,
                splits,
            } => Self::GemmFp16Qcom(GemmFp16QcomVulkanKernel::new(
                context,
                key.has_scale,
                key.has_bias,
                key.has_soft_cap,
                row_block,
                subgroups,
                key.variant,
                splits,
                key.b_layout,
            )?),
        })
    }
}

pub struct VkMatmulKernel {
    data_types: [DataType; 3],
    kernels: KernelCache<Specialization, CachedKernel>,
    output_rht: [OnceLock<ActivationTransform<Vulkan>>; 2],
    quantize_a: KernelCache<(bool, u32), ActivationQuantizeVulkanKernel>,
}

impl MatmulKernel<Vulkan> for VkMatmulKernel {
    type Error = Error;
    type WeightsLayout = GemmBLayout;

    fn new(
        _context: &VkContext,
        weights_data_type: DataType,
        input_data_type: DataType,
        output_data_type: DataType,
    ) -> Result<Self, Error> {
        let data_types = [weights_data_type, input_data_type, output_data_type];
        if !data_types.iter().all(|dt| matches!(dt, DataType::BF16 | DataType::F32)) {
            return Err(VkKernelError::KernelVariant {
                kernel: "Matmul",
                data_types: Box::new(data_types),
                values: Box::new([]),
            }
            .into());
        }
        Ok(Self {
            data_types,
            kernels: KernelCache::default(),
            output_rht: [OnceLock::new(), OnceLock::new()],
            quantize_a: KernelCache::default(),
        })
    }

    fn select_activation_quantization(
        &self,
        shape: &MatmulShape,
        context: &VkContext,
    ) -> Option<ActivationQuantization> {
        VkMatmulPlan::a8_quantization(
            &kernel_shape(shape),
            self.data_types,
            context.device().physical_device.capabilities,
        )
    }

    fn activation_preparation(
        &self,
        shape: &MatmulShape,
        _weights_layout: GemmBLayout,
        context: &VkContext,
    ) -> ActivationFormat {
        self.select_activation_quantization(shape, context).map_or(ActivationFormat::Bf16, ActivationFormat::Int8)
    }

    fn select_activation_format(
        &self,
        bf16_shape: &MatmulShape,
        _weights_layout: GemmBLayout,
        prepared: ActivationFormat,
        context: &VkContext,
    ) -> ActivationFormat {
        match prepared {
            ActivationFormat::Int8(_)
                if VkMatmulPlan::a8_rows(bf16_shape.m, context.device().physical_device.capabilities) =>
            {
                prepared
            },
            _ => ActivationFormat::Bf16,
        }
    }

    fn optimize_weights_layout(
        &self,
        a8_shape: &MatmulShape,
        weights: &mut <Vulkan as Backend>::GlobalGpuBuffer,
        context: &VkContext,
    ) -> Result<(GemmBLayout, bool), Error> {
        let shape = kernel_shape(a8_shape);
        let capabilities = context.device().physical_device.capabilities;
        let (n, k) = (shape.n, shape.k);
        if matches!(shape.b, WeightFormat::FullPrecision)
            && self.data_types == [DataType::BF16; 3]
            && capabilities.contains(VkDeviceCapabilities::QCOM_COOPMAT_FP)
            && n.is_multiple_of(64)
            && k.is_multiple_of(16)
        {
            let mut tiles = context.create_buffer_gpu((u64::from(n) * u64::from(k) * 2) as usize)?;
            let mut cmd = context.create_command_buffer(Some("prepare FP16 GEMM B layout"), None)?;
            GemmPrepareFp16BLayout64VulkanKernel::new(context)?.encode(&*weights, &mut tiles, k, n, &mut cmd);
            cmd.end_encoding().submit();
            *weights = tiles;
            return Ok((GemmBLayout::Tiled64, false));
        }
        let WeightFormat::Affine(q) = shape.b else {
            return Ok((GemmBLayout::RowMajor, false));
        };
        if VkMatmulPlan::a8_quantization(&shape, self.data_types, capabilities).is_none() {
            return Ok((GemmBLayout::RowMajor, q.signed_codes));
        }
        let bits = q.bits;
        let flip_sign =
            !q.signed_codes && bits == 8 && !capabilities.contains(VkDeviceCapabilities::UNSIGNED_DOT_PRODUCT);
        let signed_codes = q.signed_codes || flip_sign;
        let xor_mask = if flip_sign {
            0x8080_8080
        } else {
            0
        };
        let layout = VkMatmulPlan::tiled_layout(n, capabilities);
        if layout == GemmBLayout::RowMajor {
            if flip_sign {
                let quads = (u64::from(n) * u64::from(k) / 16) as u32;
                let mut cmd = context.create_command_buffer(Some("flip U8 weights sign"), None)?;
                GemmFlipSignInPlaceVulkanKernel::new(context)?.encode(&mut *weights, quads, &mut cmd);
                cmd.end_encoding().submit();
            }
            return Ok((GemmBLayout::RowMajor, signed_codes));
        }
        let mut tiles = context.create_buffer_gpu((u64::from(n) * u64::from(k) * u64::from(bits) / 8) as usize)?;
        let mut cmd = context.create_command_buffer(Some("prepare GEMM B layout"), None)?;
        match layout {
            GemmBLayout::Tiled64 => {
                GemmPrepareBLayout64VulkanKernel::new(context)?
                    .encode(&*weights, &mut tiles, k, n, bits, xor_mask, &mut cmd);
            },
            GemmBLayout::Tiled => {
                GemmPrepareBLayoutVulkanKernel::new(context)?.encode(
                    &*weights,
                    &mut tiles,
                    k,
                    n,
                    bits / 2,
                    xor_mask,
                    &mut cmd,
                );
            },
            GemmBLayout::RowMajor => unreachable!(),
        }
        cmd.end_encoding().submit();
        *weights = tiles;
        Ok((layout, signed_codes))
    }

    fn encode(
        &self,
        arguments: MatmulArguments<
            '_,
            Vulkan,
            impl BufferRef<Vulkan>,
            impl BufferRef<Vulkan>,
            impl BufferMut<Vulkan>,
            impl BufferRef<Vulkan>,
        >,
        command_buffer: &mut VkCommandBufferEncoding,
    ) -> Result<(), Error> {
        command_buffer.declare_work(2 * u64::from(arguments.m) * u64::from(arguments.n) * u64::from(arguments.k));
        let shape = kernel_shape(&MatmulShape::from_arguments(&arguments));
        let MatmulArguments {
            a,
            b,
            output,
            gather,
            m,
            n,
            k,
            ..
        } = arguments;
        let context = command_buffer.context().arc();
        let [weights_type, input_type, output_type] = self.data_types;
        let physical_device = &context.device().physical_device;
        let capabilities = physical_device.capabilities;
        let d_row_stride = output.checked_row_stride(n)?;
        let ops = output.ops;
        if ops.rht_factors.is_some() && !n.is_multiple_of(HADAMARD_TRANSFORM_BLOCK_SIZE) {
            return Err(precondition("n % 32 == 0 under output RHT"));
        }
        let (a_values, a8_in, column_group_sums) = match a {
            MatmulA::FullPrecision {
                values,
                offset,
            } => (Some(VkBuffer::subbuffer(values.subrange(offset..))), None, None),
            MatmulA::Int8Symmetric {
                values,
                scales,
                group_sums,
                ..
            } => (
                None,
                Some((VkBuffer::subbuffer(values), VkBuffer::subbuffer(scales), group_sums.map(VkBuffer::subbuffer))),
                None,
            ),
            MatmulA::OpenTrellis {
                values,
                column_group_sums,
                scales,
            } => (
                None,
                Some((VkBuffer::subbuffer(values), VkBuffer::subbuffer(scales), None)),
                Some(VkBuffer::subbuffer(column_group_sums)),
            ),
            MatmulA::PackedHalf {
                ..
            }
            | MatmulA::PairedRows {
                ..
            } => return Err(precondition("full-precision, A8 or trellis A")),
        };
        let b_layout = b.weights_layout();
        let mut data_types = self.data_types;
        let weights = match b {
            MatmulB::FullPrecision {
                values,
                ..
            } => WeightOperands::plain(VkBuffer::subbuffer(values)),
            MatmulB::Affine {
                codes,
                quantization: q,
                ..
            } => {
                let quantization_mode = match q.mode {
                    QuantizationMode::I8 if q.signed_codes => QuantizationMode::U8,
                    QuantizationMode::I8 => return Err(precondition("I8 codes marked as signed")),
                    QuantizationMode::U2 if q.signed_codes => return Err(precondition("U2 codes are unsigned")),
                    mode => mode,
                };
                let WeightFormat::Affine(adjusted) = shape.b else {
                    unreachable!();
                };
                WeightOperands {
                    scales: Some(VkBuffer::subbuffer(q.scales)),
                    biases: q.offset.biases().map(VkBuffer::subbuffer),
                    zero_points: q.offset.zero_points().map(VkBuffer::subbuffer),
                    scale_strides: q.params.scale_strides(),
                    zero_point_strides: q.zero_point_strides(),
                    b_prologue: adjusted.prologue(),
                    quantization_mode,
                    signed_codes: q.signed_codes,
                    group_size: adjusted.group_size,
                    ..WeightOperands::plain(VkBuffer::subbuffer(codes))
                }
            },
            MatmulB::Trellis {
                codes,
                row_scales,
                encoding: TrellisEncoding::Open(encoding),
            } => {
                let format = encoding.layout;
                if !VkMatmulPlan::decodes_open_trellis(format)
                    || !k.is_multiple_of(32)
                    || format.restart_columns.is_some_and(|cols| !k.is_multiple_of(cols))
                {
                    return Err(precondition(
                        "trellis formats the kernel decodes, with K a multiple of 32 and of the restart block",
                    ));
                }
                WeightOperands {
                    group_size: ACTIVATION_SCALE_GROUP_SIZE,
                    trellis_row_scales: Some(VkBuffer::subbuffer(row_scales)),
                    trellis: Some(TrellisLayout::Open(format)),
                    open: Some((encoding.codebook, format.code_row_bytes(k))),
                    ..WeightOperands::plain(VkBuffer::subbuffer(codes))
                }
            },
            MatmulB::Trellis {
                codes,
                row_scales,
                encoding: TrellisEncoding::TailBiting(encoding),
            } => {
                if a_values.is_none()
                    || shape.gathered
                    || [input_type, output_type] != [DataType::BF16; 2]
                    || !shape.d_transform.is_empty()
                    || !k.is_multiple_of(16)
                {
                    return Err(precondition(
                        "tail-biting requires BF16 input/output, whole tiles and no gather or fused output operations",
                    ));
                }
                data_types[0] = DataType::F32;
                WeightOperands {
                    trellis_row_scales: Some(VkBuffer::subbuffer(row_scales)),
                    trellis: Some(TrellisLayout::TailBiting(encoding.layout)),
                    tail_params: Some(encoding.params),
                    ..WeightOperands::plain(VkBuffer::subbuffer(codes))
                }
            },
        };
        let (a_alignment, b_alignment) = if weights.tail_params.is_some() {
            (4 * input_type.size_in_bytes() as u64, 4)
        } else {
            (16, 16)
        };
        if !VkBuffer::is_aligned(weights.values, b_alignment)
            || a_values.is_some_and(|a| !VkBuffer::is_aligned(a, a_alignment))
            || a8_in.is_some_and(|(codes, ..)| !VkBuffer::is_aligned(codes, 16))
        {
            return Err(precondition("A and B ranges aligned to the operand load widths"));
        }
        let plan = VkMatmulPlan::baseline(&shape, b_layout, data_types, physical_device);
        plan.check(&shape, b_layout, data_types, physical_device).map_err(precondition)?;

        let rht = ops.rht_factors.filter(|_| plan.fuses_output_rht(shape.gathered));
        // An output RHT the kernel does not fuse runs afterwards and adds the bias itself.
        let bias = ops.bias.filter(|_| ops.rht_factors.is_none() || rht.is_some());
        let ab_scale = shape.d_transform.contains(GemmDTransform::SCALE).then_some(ops.ab_scale);
        let soft_cap = ops.soft_cap;
        let base_key = Specialization {
            plan,
            variant: 0,
            has_scale: ab_scale.is_some(),
            has_bias: bias.is_some(),
            has_soft_cap: soft_cap.is_some(),
            has_rht: rht.is_some(),
            gathered: shape.gathered,
            b_prologue: weights.b_prologue,
            quantization_mode: weights.quantization_mode,
            signed_codes: weights.signed_codes,
            group_size: weights.group_size,
            b_layout,
            trellis: weights.trellis,
        };
        let mut d = output.values;
        let bias_sub = bias.map(VkBuffer::subbuffer);
        let rht_sub = rht.map(VkBuffer::subbuffer);
        let gather_first_row = gather.as_ref().map(|g| g.first_row);
        let gather_row_count = gather.as_ref().map(|g| g.row_count);
        let gather_sub = gather.map(|g| VkBuffer::subbuffer(g.indices));

        let a8_scratch = if plan.is_a8() && a8_in.is_none() {
            let quantization = VkMatmulPlan::a8_quantization(&shape, self.data_types, capabilities)
                .expect("the check gives A8 plans an A8 quantization");
            let sums = quantization.sum_group_size();
            let mut codes = command_buffer.allocate_scratch_for_shape(&[m * k], DataType::I8)?;
            let mut a_scales =
                command_buffer.allocate_scratch_for_shape(&[m * k / ACTIVATION_SCALE_GROUP_SIZE], DataType::F32)?;
            let mut group_sums = sums
                .map(|group| command_buffer.allocate_scratch_for_shape(&[m * k / group], DataType::I32))
                .transpose()?;
            let quantize_key = (quantization.code_layout().is_grouped_by_nibble(), sums.unwrap_or(0));
            let kernel = self.quantize_a.get_or_try_insert(quantize_key, || {
                ActivationQuantizeVulkanKernel::new(&context, input_type, quantize_key.0, quantize_key.1)
            })?;
            kernel.encode(
                a_values.expect("A without A8 is full-precision"),
                &mut codes,
                &mut a_scales,
                group_sums.as_mut(),
                m,
                k,
                command_buffer,
            );
            Some((codes, a_scales, group_sums))
        } else {
            None
        };
        let a8 = match a8_in {
            Some(operands) => Some(operands),
            None => a8_scratch
                .as_ref()
                .map(|(c, s, g)| (VkBuffer::subbuffer(c), VkBuffer::subbuffer(s), g.as_ref().map(VkBuffer::subbuffer))),
        };

        let splits = plan.splits();
        let mut partials = (splits > 1)
            .then(|| command_buffer.allocate_scratch_for_shape(&[splits * m * n], DataType::U32))
            .transpose()?;
        let phases = if splits == 1 {
            0..1
        } else {
            1..3
        };
        let (trellis_codebook, trellis_row_bytes) = weights.open.unzip();
        let args = GemmArgs {
            m,
            n,
            k,
            d_row_stride,
            scale_output_stride: weights.scale_strides.output_stride,
            scale_group_stride: weights.scale_strides.group_stride,
            zero_point_output_stride: weights.zero_point_strides.output_stride,
            zero_point_group_stride: weights.zero_point_strides.group_stride,
            ab_scale: ab_scale.unwrap_or(0.0),
            soft_cap: soft_cap.unwrap_or(0.0),
            gather_first_row: gather_first_row.unwrap_or(0),
            gather_row_count: gather_row_count.unwrap_or(0),
            flags: u32::from(VkBuffer::is_aligned(d.as_ref(), 16) && d_row_stride.is_multiple_of(8)),
        };

        macro_rules! encode_fp {
            ($kernel:expr $(, $extra:expr)*) => {
                $kernel.encode(
                    weights.values,
                    weights.scales,
                    weights.biases,
                    weights.zero_points,
                    a_values.expect("floating-point matmul requires floating-point A"),
                    d.reborrow(),
                    bias_sub,
                    $($extra,)*
                    args,
                    command_buffer,
                )
            };
        }
        macro_rules! encode_int8 {
            ($kernel:expr, $aux:expr) => {{
                let (codes, a_scales, group_sums) = a8.expect("A8 matmul requires A8 operands");
                $kernel.encode(
                    weights.values,
                    weights.scales,
                    weights.biases,
                    weights.zero_points,
                    codes,
                    a_scales,
                    group_sums,
                    d.reborrow(),
                    bias_sub,
                    $aux,
                    rht_sub,
                    weights.trellis_row_scales,
                    column_group_sums,
                    trellis_codebook,
                    trellis_row_bytes,
                    args,
                    command_buffer,
                )
            }};
        }

        for phase in phases {
            let variant = match plan {
                VkMatmulPlan::Gemm(tiling) => {
                    u32::from(m.is_multiple_of(tiling.block_m()))
                        | (u32::from(n.is_multiple_of(tiling.block_n())) << 1)
                        | (u32::from(k.is_multiple_of(tiling.block_k())) << 2)
                },
                _ => phase,
            };
            let key = Specialization {
                variant,
                ..base_key
            };
            let kernel =
                self.kernels.get_or_try_insert(key, || CachedKernel::new(&context, data_types, capabilities, key))?;
            match &*kernel {
                CachedKernel::Gemv(kernel) => {
                    encode_fp!(kernel, gather_sub, weights.trellis_row_scales, weights.tail_params)
                },
                CachedKernel::Gemm(kernel) => encode_fp!(kernel, weights.trellis_row_scales, weights.tail_params),
                CachedKernel::GemmTensor(kernel) => encode_fp!(kernel),
                CachedKernel::GemvInt8(kernel) => encode_int8!(kernel, gather_sub),
                CachedKernel::GemvInt8Qcom(kernel) => encode_int8!(kernel, gather_sub),
                CachedKernel::GemvFp16Qcom(kernel) => kernel.encode(
                    weights.values,
                    a_values.expect("GemvFp16Qcom requires full-precision A"),
                    d.reborrow(),
                    bias_sub,
                    gather_sub,
                    args,
                    command_buffer,
                ),
                CachedKernel::GemmInt8(kernel) => encode_int8!(kernel, partials.as_mut()),
                CachedKernel::GemmInt8Qcom(kernel) => encode_int8!(kernel, partials.as_mut()),
                CachedKernel::GemmFp16Qcom(kernel) => kernel.encode(
                    weights.values,
                    a_values.expect("GemmFpQcom requires full-precision A"),
                    d.reborrow(),
                    bias_sub,
                    partials.as_mut(),
                    args,
                    command_buffer,
                ),
            }
        }

        if let Some(factors) = ops.rht_factors.filter(|_| rht.is_none()) {
            let transform = get_or_try_init(&self.output_rht[usize::from(ops.bias.is_some())], || {
                ActivationTransform::output_rht(
                    context.as_ref(),
                    output_type,
                    ops.bias.map(|_| weights_type),
                    HADAMARD_TRANSFORM_BLOCK_SIZE,
                    true,
                )
            })?;
            transform.encode_fp_in_place(d, Some(factors), ops.bias, m, n, command_buffer);
        }
        Ok(())
    }
}

/// One group per row has the same scale at every column, so the kernels read it as 128-column groups.
fn kernel_shape(shape: &MatmulShape) -> MatmulShape {
    let mut shape = *shape;
    if let WeightFormat::Affine(q) = &mut shape.b
        && q.group_size >= shape.k
        && let Some(group) = [128, 64, 32, 16].into_iter().find(|&g| shape.k.is_multiple_of(g))
    {
        q.group_size = group;
    }
    shape
}

fn precondition(condition: &'static str) -> Error {
    VkKernelError::KernelPrecondition {
        kernel: "Matmul",
        condition,
    }
    .into()
}
