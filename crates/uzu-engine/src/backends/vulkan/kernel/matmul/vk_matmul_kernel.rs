use std::{
    collections::{HashMap, hash_map::Entry},
    hash::Hash,
    ops::Range,
    sync::Arc,
};

use crate::{
    backends::{
        common::{
            Backend, BufferMut, BufferRef, CommandBufferEncoding, Context, CpuBuffer, GlobalBufferCpuGpu,
            gpu_types::{
                gemm::{GemmBPrologueKind, GemmDTransform},
                hadamard_order::HADAMARD_TRANSFORM_BLOCK_SIZE,
                quantization::QuantizationMode,
                trellis::TrellisCodebook,
            },
            kernel::{
                ActivationQuantization, ActivationTransform,
                activation_transform::ACTIVATION_SCALE_GROUP_SIZE,
                matmul::{
                    ActivationFormat, MatmulA, MatmulArguments, MatmulB, MatmulKernel, MatmulShape, QuantizedB,
                    TrellisFormat,
                },
            },
        },
        vulkan::{
            ActivationQuantizeVulkanKernel, Error, GemmFp16QcomVulkanKernel, GemmInt8K16VulkanKernel,
            GemmInt8NvVulkanKernel, GemmInt8QcomVulkanKernel, GemmInt8VulkanKernel, GemmPrepareBLayout64VulkanKernel,
            GemmPrepareBLayoutVulkanKernel, GemmPrepareFp16BLayout64VulkanKernel, GemmTensorFp16VulkanKernel,
            GemmTensorVulkanKernel, GemmVulkanKernel, GemvFp16QcomVulkanKernel, GemvInt8QcomVulkanKernel,
            GemvInt8VulkanKernel, GemvVulkanKernel, VkBuffer, VkCommandBufferEncoding, VkContext, VkDeviceCapabilities,
            VkKernelError, Vulkan, gpu_types::gemm_b_layout::GemmBLayout, kernel::matmul::VkMatmulPlan,
        },
    },
    data_type::DataType,
};

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct Specialization {
    plan: VkMatmulPlan,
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
    trellis: Option<TrellisFormat>,
}

/// Trellis operands that the GEMV reads together: present exactly for trellis A with trellis B.
struct VkTrellis<'a> {
    row_scales: (&'a Arc<VkBuffer>, Range<u64>),
    column_group_sums: (&'a Arc<VkBuffer>, Range<u64>),
    codebook: TrellisCodebook,
    format: TrellisFormat,
}

pub struct VkMatmulKernel {
    data_types: [DataType; 3],
    gemv: HashMap<Specialization, GemvVulkanKernel>,
    gemm: HashMap<(Specialization, u32), GemmVulkanKernel>,
    gemm_tensor: HashMap<Specialization, GemmTensorVulkanKernel>,
    gemm_tensor_fp16: HashMap<Specialization, GemmTensorFp16VulkanKernel>,
    gemv_int8: HashMap<Specialization, GemvInt8VulkanKernel>,
    gemv_int8_qcom: HashMap<Specialization, GemvInt8QcomVulkanKernel>,
    gemv_fp16_qcom: HashMap<Specialization, GemvFp16QcomVulkanKernel>,
    gemm_int8: HashMap<(Specialization, u32), GemmInt8VulkanKernel>,
    gemm_int8_nv: HashMap<(Specialization, u32), GemmInt8NvVulkanKernel>,
    gemm_int8_k16: HashMap<(Specialization, u32), GemmInt8K16VulkanKernel>,
    gemm_int8_qcom: HashMap<(Specialization, u32), GemmInt8QcomVulkanKernel>,
    gemm_fp16_qcom: HashMap<(Specialization, u32), GemmFp16QcomVulkanKernel>,
    output_rht: HashMap<bool, ActivationTransform<Vulkan>>,
    quantize_a: HashMap<(bool, u32), ActivationQuantizeVulkanKernel>,
}

impl MatmulKernel for VkMatmulKernel {
    type Backend = Vulkan;
    type Error = Error;
    type WeightsLayout = GemmBLayout;

    fn new(
        _context: &VkContext,
        weights_data_type: DataType,
        input_data_type: DataType,
        output_data_type: DataType,
    ) -> Result<Self, Error> {
        let data_types = [weights_data_type, input_data_type, output_data_type];
        if !data_types.iter().all(|data_type| matches!(data_type, DataType::BF16 | DataType::F32)) {
            return Err(VkKernelError::KernelVariant {
                kernel: "Matmul",
                data_types: Box::new(data_types),
                values: Box::new([]),
            }
            .into());
        }
        Ok(Self {
            data_types,
            gemv: HashMap::new(),
            gemm: HashMap::new(),
            gemm_tensor: HashMap::new(),
            gemm_tensor_fp16: HashMap::new(),
            gemv_int8: HashMap::new(),
            gemv_int8_qcom: HashMap::new(),
            gemv_fp16_qcom: HashMap::new(),
            gemm_int8: HashMap::new(),
            gemm_int8_nv: HashMap::new(),
            gemm_int8_k16: HashMap::new(),
            gemm_int8_qcom: HashMap::new(),
            gemm_fp16_qcom: HashMap::new(),
            output_rht: HashMap::new(),
            quantize_a: HashMap::new(),
        })
    }

    fn select_activation_quantization(
        &self,
        shape: &MatmulShape,
        context: &VkContext,
    ) -> Option<ActivationQuantization> {
        let capabilities = context.device().physical_device.capabilities;
        VkMatmulPlan::a8_quantization(&kernel_shape(shape), self.data_types, capabilities)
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
        let capabilities = context.device().physical_device.capabilities;
        match prepared {
            ActivationFormat::Int8(_) if VkMatmulPlan::a8_rows(bf16_shape.m, capabilities) => prepared,
            _ => ActivationFormat::Bf16,
        }
    }

    fn optimize_weights_layout(
        &self,
        a8_shape: &MatmulShape,
        weights: &mut <Vulkan as Backend>::GlobalGpuBuffer,
        context: &VkContext,
    ) -> Result<(GemmBLayout, bool), Error> {
        let a8_shape = &kernel_shape(a8_shape);
        let capabilities = context.device().physical_device.capabilities;
        if !a8_shape.is_quant()
            && self.data_types == [DataType::BF16; 3]
            && capabilities.contains(VkDeviceCapabilities::QCOM_COOPMAT_FP)
            && a8_shape.n.is_multiple_of(64)
            && a8_shape.k.is_multiple_of(16)
        {
            let (n, k) = (a8_shape.n, a8_shape.k);
            let bytes = u64::from(n) * u64::from(k) * 2;
            let tiles = context.create_buffer_gpu(bytes as usize)?;
            let mut command_buffer = context.create_command_buffer(Some("prepare FP16 GEMM B layout"), None)?;
            let kernel = GemmPrepareFp16BLayout64VulkanKernel::new(context)?;
            kernel.encode((&*weights, 0..bytes), (&tiles, 0..bytes), k, n, &mut command_buffer);
            drop(command_buffer.end_encoding().try_submit()?);
            *weights = tiles;
            return Ok((GemmBLayout::Tiled64, a8_shape.signed_codes));
        }
        if VkMatmulPlan::a8_quantization(a8_shape, self.data_types, capabilities).is_none() {
            return Ok((GemmBLayout::RowMajor, a8_shape.signed_codes));
        }
        let signed_codes = a8_shape.signed_codes || a8_shape.b_bits == Some(8);
        if !a8_shape.signed_codes && signed_codes {
            let mut codes = VkContext::wait(context.copyout::<u8>(&*weights))?;
            let (prefix, words, suffix) = bytemuck::pod_align_to_mut::<u8, u64>(&mut codes);
            words.iter_mut().for_each(|word| *word ^= 0x8080_8080_8080_8080);
            prefix.iter_mut().chain(suffix.iter_mut()).for_each(|code| *code ^= 0x80);
            let mut signed = context.create_buffer_cpu_gpu(codes.len())?;
            signed.copyin(&codes);
            *weights = signed.handoff()?;
        }
        let (n, k) = (a8_shape.n, a8_shape.k);
        let Some(bits) = a8_shape.b_bits else {
            return Ok((GemmBLayout::RowMajor, signed_codes));
        };
        let layout = VkMatmulPlan::tiled_layout(n, capabilities);
        if layout == GemmBLayout::RowMajor {
            return Ok((GemmBLayout::RowMajor, signed_codes));
        }
        let bytes = u64::from(n) * u64::from(k) * u64::from(bits) / 8;
        let tiles = context.create_buffer_gpu(bytes as usize)?;
        let mut command_buffer = context.create_command_buffer(Some("prepare GEMM B layout"), None)?;
        match layout {
            GemmBLayout::Tiled64 => {
                let kernel = GemmPrepareBLayout64VulkanKernel::new(context)?;
                kernel.encode((&*weights, 0..bytes), (&tiles, 0..bytes), k, n, bits, &mut command_buffer);
            },
            GemmBLayout::Tiled => {
                let kernel = GemmPrepareBLayoutVulkanKernel::new(context)?;
                kernel.encode((&*weights, 0..bytes), (&tiles, 0..bytes), k, n, bits / 2, &mut command_buffer);
            },
            GemmBLayout::RowMajor => unreachable!(),
        }
        drop(command_buffer.end_encoding().try_submit()?);
        *weights = tiles;
        Ok((layout, signed_codes))
    }

    fn encode(
        &mut self,
        arguments: MatmulArguments<
            '_,
            Vulkan,
            impl BufferRef<Backend = Vulkan>,
            impl BufferRef<Backend = Vulkan>,
            impl BufferMut<Backend = Vulkan>,
            impl BufferRef<Backend = Vulkan>,
        >,
        command_buffer: &mut VkCommandBufferEncoding,
    ) -> Result<(), Error> {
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
        command_buffer.declare_work(2 * u64::from(m) * u64::from(n) * u64::from(k));
        let [weights_type, input_type, output_type] = self.data_types;
        let physical_device = &context.device().physical_device;
        let capabilities = physical_device.capabilities;
        let d_row_stride = output.checked_row_stride(n)?;
        let ops = output.ops;
        if ops.rht_factors.is_some() && !n.is_multiple_of(HADAMARD_TRANSFORM_BLOCK_SIZE) {
            return Err(precondition("n % 32 == 0 under output RHT"));
        }
        let (a_values, a8, column_group_sums) = match a {
            MatmulA::FullPrecision {
                values,
                offset,
            } => (Some(VkBuffer::resolve_ref(values.subrange(offset..))), None, None),
            MatmulA::Int8Symmetric {
                values,
                scales,
                group_sums,
                ..
            } => {
                let a8 = (VkBuffer::resolve_ref(values), VkBuffer::resolve_ref(scales));
                (None, Some((a8.0, a8.1, group_sums.map(VkBuffer::resolve_ref))), None)
            },
            MatmulA::Trellis {
                values,
                column_group_sums,
                scales,
            } => (
                None,
                Some((VkBuffer::resolve_ref(values), VkBuffer::resolve_ref(scales), None)),
                Some(VkBuffer::resolve_ref(column_group_sums)),
            ),
            MatmulA::PackedHalf {
                ..
            } => return Err(precondition("full-precision, A8 or trellis A")),
        };
        let b_layout = b.weights_layout();
        let (b_values, quantized, trellis) = match (b, column_group_sums) {
            (
                MatmulB::FullPrecision {
                    b,
                    ..
                },
                None,
            ) => (b, None, None),
            (MatmulB::Quantized(quantized), None) => (quantized.codes, Some(quantized), None),
            (
                MatmulB::Trellis {
                    codes,
                    row_scales,
                    codebook,
                    format,
                },
                Some(column_group_sums),
            ) => (
                codes,
                None,
                Some(VkTrellis {
                    row_scales: VkBuffer::resolve_ref(row_scales),
                    column_group_sums,
                    codebook,
                    format,
                }),
            ),
            _ => return Err(precondition("trellis A exactly with trellis B")),
        };
        let quantization_mode = match quantized.as_ref().map_or(QuantizationMode::U8, |quantized| quantized.mode) {
            QuantizationMode::I8 if shape.signed_codes => QuantizationMode::U8,
            QuantizationMode::I8 => return Err(precondition("I8 codes marked as signed")),
            QuantizationMode::U2 if shape.signed_codes => return Err(precondition("U2 codes are unsigned")),
            mode => mode,
        };
        let b_range = VkBuffer::resolve_ref(b_values);
        let aligned =
            |(buffer, range): &(&Arc<VkBuffer>, Range<u64>)| (buffer.device_address() + range.start).is_multiple_of(16);
        if !aligned(&b_range)
            || !a_values.as_ref().is_none_or(aligned)
            || !a8.as_ref().is_none_or(|(codes, ..)| aligned(codes))
        {
            return Err(precondition("A, A8 codes and B ranges starting 16-byte aligned"));
        }
        if let Some(trellis) = &trellis {
            let format = trellis.format;
            if !VkMatmulPlan::decodes_trellis(format)
                || !k.is_multiple_of(32)
                || format.restart_columns.is_some_and(|columns| !k.is_multiple_of(columns))
            {
                return Err(precondition(
                    "trellis formats the kernel decodes, with K a multiple of 32 and of the restart block",
                ));
            }
            let weight_rows = gather.as_ref().map_or(n, |gather| gather.row_count);
            if u64::from(weight_rows) * u64::from(format.code_row_bytes(k)) > b_range.1.end - b_range.1.start {
                return Err(precondition("trellis codes cover every weight row"));
            }
        }
        let plan = VkMatmulPlan::baseline(&shape, b_layout, self.data_types, physical_device);
        plan.check(&shape, b_layout, self.data_types, physical_device).map_err(precondition)?;

        let scales = quantized.as_ref().map(|quantized| VkBuffer::resolve_ref(quantized.scales));
        let biases = quantized.as_ref().and_then(QuantizedB::biases).map(VkBuffer::resolve_ref);
        let zero_points = quantized.as_ref().and_then(QuantizedB::zero_points).map(VkBuffer::resolve_ref);
        let (scale_output, scale_group) = quantized
            .as_ref()
            .map(|quantized| quantized.params.scale_strides())
            .map(|strides| (strides.output_stride, strides.group_stride))
            .unzip();
        let (zero_point_output, zero_point_group) = quantized
            .as_ref()
            .filter(|quantized| quantized.zero_points().is_some())
            .map(QuantizedB::zero_point_strides)
            .map(|strides| (strides.output_stride, strides.group_stride))
            .unzip();
        let rht = ops.rht_factors.filter(|_| plan.fuses_output_rht());
        // An output RHT the kernel does not fuse runs afterwards and adds the bias itself.
        let bias = ops.bias.filter(|_| ops.rht_factors.is_none() || rht.is_some());
        let ab_scale = shape.d_transform.contains(GemmDTransform::SCALE).then_some(ops.ab_scale);
        let soft_cap = ops.soft_cap;
        let key = Specialization {
            plan,
            has_scale: ab_scale.is_some(),
            has_bias: bias.is_some(),
            has_soft_cap: soft_cap.is_some(),
            has_rht: rht.is_some(),
            gathered: shape.gathered,
            b_prologue: shape.b_prologue,
            quantization_mode,
            signed_codes: shape.signed_codes,
            // Trellis has no weight groups; the GEMV still divides by the group size, so it takes the A8 tile.
            group_size: match trellis {
                Some(_) => ACTIVATION_SCALE_GROUP_SIZE,
                None => shape.b_group_size.unwrap_or(0),
            },
            b_layout,
            trellis: trellis.as_ref().map(|trellis| trellis.format),
        };
        let d = output.values;
        let d_range = VkBuffer::resolve_ref(d.as_ref());
        let bias_range = bias.map(VkBuffer::resolve_ref);
        let rht_range = rht.map(VkBuffer::resolve_ref);
        let gather_window = gather.as_ref().map(|gather| (gather.first_row, gather.row_count));
        let gather = gather.map(|gather| VkBuffer::resolve_ref(gather.indices));

        let a8_scratch = match (plan, &a8) {
            (
                VkMatmulPlan::GemvInt8 {
                    ..
                }
                | VkMatmulPlan::GemvInt8Qcom {
                    ..
                }
                | VkMatmulPlan::GemmInt8 {
                    ..
                }
                | VkMatmulPlan::GemmInt8Qcom {
                    ..
                },
                None,
            ) => {
                let quantization = VkMatmulPlan::a8_quantization(&shape, self.data_types, capabilities)
                    .expect("the check gives A8 plans an A8 quantization");
                let sums = quantization.sum_group_size();
                let scratch = (
                    command_buffer.allocate_scratch_for_shape(&[m * k], DataType::I8)?,
                    command_buffer.allocate_scratch_for_shape(&[m * k / ACTIVATION_SCALE_GROUP_SIZE], DataType::F32)?,
                    sums.map(|group| command_buffer.allocate_scratch_for_shape(&[m * k / group], DataType::I32))
                        .transpose()?,
                );
                let quantize_key = (quantization.code_layout().is_grouped_by_nibble(), sums.unwrap_or(0));
                let kernel = cached(&mut self.quantize_a, quantize_key, || {
                    ActivationQuantizeVulkanKernel::new(&context, input_type, quantize_key.0, quantize_key.1)
                })?;
                kernel.encode(
                    a_values.as_ref().expect("A without A8 is full-precision").clone(),
                    VkBuffer::resolve_ref(&scratch.0),
                    VkBuffer::resolve_ref(&scratch.1),
                    scratch.2.as_ref().map(VkBuffer::resolve_ref),
                    m,
                    k,
                    command_buffer,
                );
                Some(scratch)
            },
            _ => None,
        };
        let a8 = a8.or_else(|| {
            a8_scratch.as_ref().map(|scratch| {
                (
                    VkBuffer::resolve_ref(&scratch.0),
                    VkBuffer::resolve_ref(&scratch.1),
                    scratch.2.as_ref().map(VkBuffer::resolve_ref),
                )
            })
        });

        match plan {
            VkMatmulPlan::Gemv(tile) => {
                let kernel = cached(&mut self.gemv, key, || {
                    GemvVulkanKernel::new(
                        &context,
                        input_type,
                        weights_type,
                        output_type,
                        tile.input_row_tile,
                        tile.results_per_simdgroup,
                        key.has_scale,
                        key.has_bias,
                        key.has_soft_cap,
                        key.gathered,
                        key.b_prologue,
                        key.quantization_mode,
                        key.signed_codes,
                        key.group_size,
                        tile.num_simdgroups,
                        tile.group_lanes,
                        tile.input_aligned,
                        tile.full_tile,
                        key.b_layout,
                    )
                })?;
                kernel.encode(
                    b_range,
                    scales,
                    biases,
                    zero_points,
                    a_values.expect("the baseline plans full-precision kernels for full-precision A"),
                    d_range,
                    bias_range,
                    gather,
                    k,
                    n,
                    m,
                    d_row_stride,
                    scale_output,
                    scale_group,
                    zero_point_output,
                    zero_point_group,
                    ab_scale,
                    soft_cap,
                    gather_window.map(|(first_row, _)| first_row),
                    gather_window.map(|(_, row_count)| row_count),
                    command_buffer,
                );
            },
            VkMatmulPlan::GemmTensor(tiling) => {
                let a_range = a_values.expect("the baseline plans full-precision kernels for full-precision A");
                macro_rules! gemm_tensor {
                    ($cache:expr, $kernel:ident) => {{
                        let kernel = cached(&mut $cache, key, || {
                            $kernel::new(
                                &context,
                                weights_type,
                                output_type,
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
                            )
                        })?;
                        kernel.encode(
                            b_range,
                            scales,
                            biases,
                            zero_points,
                            a_range,
                            d_range,
                            bias_range,
                            k,
                            n,
                            m,
                            d_row_stride,
                            scale_output,
                            scale_group,
                            zero_point_output,
                            zero_point_group,
                            ab_scale,
                            soft_cap,
                            command_buffer,
                        )
                    }};
                }
                if capabilities.contains(VkDeviceCapabilities::BF16_TENSOR_CORES) {
                    gemm_tensor!(self.gemm_tensor, GemmTensorVulkanKernel);
                } else {
                    gemm_tensor!(self.gemm_tensor_fp16, GemmTensorFp16VulkanKernel);
                }
            },
            VkMatmulPlan::Gemm(tiling) => {
                let alignment = u32::from(m.is_multiple_of(tiling.block_m()))
                    | (u32::from(n.is_multiple_of(tiling.block_n())) * 2)
                    | (u32::from(k.is_multiple_of(tiling.block_k())) * 4);
                let kernel = cached(&mut self.gemm, (key, alignment), || {
                    GemmVulkanKernel::new(
                        &context,
                        input_type,
                        weights_type,
                        output_type,
                        key.has_scale,
                        key.has_bias,
                        key.has_soft_cap,
                        key.b_prologue,
                        key.quantization_mode,
                        key.signed_codes,
                        key.group_size,
                        tiling,
                        alignment,
                        tiling.simdgroups(),
                        tiling.scalar_staging(true, input_type.size_in_bytes() as u32),
                        tiling.scalar_staging(false, weights_type.size_in_bytes() as u32),
                    )
                })?;
                kernel.encode(
                    b_range,
                    scales,
                    biases,
                    zero_points,
                    a_values.expect("the baseline plans full-precision kernels for full-precision A"),
                    d_range,
                    bias_range,
                    k,
                    n,
                    m,
                    d_row_stride,
                    scale_output,
                    scale_group,
                    zero_point_output,
                    zero_point_group,
                    ab_scale,
                    soft_cap,
                    command_buffer,
                );
            },
            VkMatmulPlan::GemvInt8 {
                rows,
                input_rows,
            } => {
                let (codes, a_scales, group_sums) = a8.expect("A8 scratch is populated for GemvInt8");
                let kernel = cached(&mut self.gemv_int8, key, || {
                    GemvInt8VulkanKernel::new(
                        &context,
                        weights_type,
                        output_type,
                        key.trellis.is_some(),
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
                        key.trellis.map_or(0, |trellis| trellis.vector_width),
                        key.trellis.map_or(0, |trellis| trellis.transition_bits),
                        key.trellis.and_then(|trellis| trellis.restart_columns).unwrap_or(0),
                    )
                })?;
                kernel.encode(
                    b_range,
                    scales,
                    biases,
                    zero_points,
                    codes,
                    a_scales,
                    group_sums,
                    d_range,
                    bias_range,
                    gather,
                    rht_range,
                    trellis.as_ref().map(|trellis| trellis.row_scales.clone()),
                    trellis.as_ref().map(|trellis| trellis.column_group_sums.clone()),
                    trellis.as_ref().map(|trellis| trellis.codebook),
                    trellis.as_ref().map(|trellis| trellis.format.code_row_bytes(k)),
                    k,
                    n,
                    m,
                    d_row_stride,
                    scale_output,
                    scale_group,
                    zero_point_output,
                    zero_point_group,
                    ab_scale,
                    soft_cap,
                    gather_window.map(|(first_row, _)| first_row),
                    gather_window.map(|(_, row_count)| row_count),
                    command_buffer,
                );
            },
            VkMatmulPlan::GemvInt8Qcom {
                input_rows,
            } => {
                let (codes, a_scales, group_sums) = a8.expect("A8 scratch is populated for GemvInt8Qcom");
                let kernel = cached(&mut self.gemv_int8_qcom, key, || {
                    GemvInt8QcomVulkanKernel::new(
                        &context,
                        weights_type,
                        output_type,
                        key.trellis.is_some(),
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
                        key.trellis.map_or(0, |trellis| trellis.vector_width),
                        key.trellis.map_or(0, |trellis| trellis.transition_bits),
                        key.trellis.and_then(|trellis| trellis.restart_columns).unwrap_or(0),
                    )
                })?;
                kernel.encode(
                    b_range,
                    scales,
                    biases,
                    zero_points,
                    codes,
                    a_scales,
                    group_sums,
                    d_range,
                    bias_range,
                    gather,
                    rht_range,
                    trellis.as_ref().map(|trellis| trellis.row_scales.clone()),
                    trellis.as_ref().map(|trellis| trellis.column_group_sums.clone()),
                    trellis.as_ref().map(|trellis| trellis.codebook),
                    trellis.as_ref().map(|trellis| trellis.format.code_row_bytes(k)),
                    k,
                    n,
                    m,
                    d_row_stride,
                    scale_output,
                    scale_group,
                    zero_point_output,
                    zero_point_group,
                    ab_scale,
                    soft_cap,
                    gather_window.map(|(first_row, _)| first_row),
                    gather_window.map(|(_, row_count)| row_count),
                    command_buffer,
                );
            },
            VkMatmulPlan::GemmInt8 {
                element_fold,
                row_block,
                simdgroups,
                stage_depth,
                prefetch,
                splits,
                k_slices,
            } => {
                let (codes, a_scales, group_sums) = a8.expect("the baseline plans GemmInt8 for A8 activations only");
                let partials = (splits > 1)
                    .then(|| command_buffer.allocate_scratch_for_shape(&[splits * m * n], DataType::U32))
                    .transpose()?;
                let partials_range = partials.as_ref().map(VkBuffer::resolve_ref);
                let phases = if splits == 1 {
                    0..1
                } else {
                    1..3
                };
                macro_rules! gemm_int8 {
                    ($cache:expr, $kernel:ident, $phase:ident $(, $depth:expr, $prefetch:expr, $k_slices:expr)?) => {{
                        let kernel = cached(&mut $cache, (key, $phase), || {
                            $kernel::new(
                                &context,
                                weights_type,
                                output_type,
                                key.trellis.is_some(),
                                key.has_scale,
                                key.has_bias,
                                key.has_soft_cap,
                                key.b_prologue,
                                key.quantization_mode,
                                key.signed_codes,
                                key.group_size,
                                row_block,
                                plan.int8_shared_words(),
                                $phase,
                                splits,
                                key.b_layout,
                                simdgroups,
                                key.has_rht,
                                $($depth, $prefetch, $k_slices,)?
                                key.trellis.map_or(0, |trellis| trellis.vector_width),
                                key.trellis.map_or(0, |trellis| trellis.transition_bits),
                                key.trellis.and_then(|trellis| trellis.restart_columns).unwrap_or(0),
                            )
                        })?;
                        kernel.encode(
                            b_range.clone(),
                            scales.clone(),
                            biases.clone(),
                            zero_points.clone(),
                            codes.clone(),
                            a_scales.clone(),
                            group_sums.clone(),
                            d_range.clone(),
                            bias_range.clone(),
                            partials_range.clone(),
                            rht_range.clone(),
                            trellis.as_ref().map(|trellis| trellis.row_scales.clone()),
                            trellis.as_ref().map(|trellis| trellis.column_group_sums.clone()),
                            trellis.as_ref().map(|trellis| trellis.codebook),
                            trellis.as_ref().map(|trellis| trellis.format.code_row_bytes(k)),
                            k,
                            n,
                            m,
                            d_row_stride,
                            scale_output,
                            scale_group,
                            zero_point_output,
                            zero_point_group,
                            ab_scale,
                            soft_cap,
                            command_buffer,
                        )
                    }};
                }
                for phase in phases {
                    if element_fold {
                        gemm_int8!(self.gemm_int8_nv, GemmInt8NvVulkanKernel, phase, stage_depth, prefetch, k_slices);
                    } else if capabilities.contains(VkDeviceCapabilities::INT8_TENSOR_CORES_K32) {
                        gemm_int8!(self.gemm_int8, GemmInt8VulkanKernel, phase);
                    } else {
                        gemm_int8!(self.gemm_int8_k16, GemmInt8K16VulkanKernel, phase);
                    }
                }
            },
            VkMatmulPlan::GemvFp16Qcom {
                input_rows,
            } => {
                let a_range = a_values.expect("the baseline plans GemvFp16Qcom for full-precision A");
                let kernel = cached(&mut self.gemv_fp16_qcom, key, || {
                    GemvFp16QcomVulkanKernel::new(
                        &context,
                        key.has_scale,
                        key.has_bias,
                        key.has_soft_cap,
                        input_rows,
                        key.b_layout,
                        key.gathered,
                    )
                })?;
                kernel.encode(
                    b_range,
                    a_range,
                    d_range,
                    bias_range,
                    gather,
                    k,
                    n,
                    m,
                    d_row_stride,
                    ab_scale,
                    soft_cap,
                    gather_window.map(|(first_row, _)| first_row),
                    gather_window.map(|(_, row_count)| row_count),
                    command_buffer,
                );
            },
            VkMatmulPlan::GemmInt8Qcom {
                row_block,
                subgroups,
                splits,
            } => {
                let (codes, a_scales, group_sums) =
                    a8.expect("the baseline plans GemmInt8Qcom for A8 or trellis activations only");
                let partials = (splits > 1)
                    .then(|| command_buffer.allocate_scratch_for_shape(&[splits * m * n], DataType::U32))
                    .transpose()?;
                let partials_range = partials.as_ref().map(VkBuffer::resolve_ref);
                let phases = if splits == 1 {
                    0..1
                } else {
                    1..3
                };
                for phase in phases {
                    let kernel = cached(&mut self.gemm_int8_qcom, (key, phase), || {
                        GemmInt8QcomVulkanKernel::new(
                            &context,
                            weights_type,
                            output_type,
                            key.trellis.is_some(),
                            key.has_scale,
                            key.has_bias,
                            key.has_soft_cap,
                            key.b_prologue,
                            key.quantization_mode,
                            key.signed_codes,
                            key.group_size,
                            row_block,
                            subgroups,
                            phase,
                            splits,
                            key.b_layout,
                            key.has_rht,
                            key.trellis.map_or(0, |trellis| trellis.vector_width),
                            key.trellis.map_or(0, |trellis| trellis.transition_bits),
                            key.trellis.and_then(|trellis| trellis.restart_columns).unwrap_or(0),
                        )
                    })?;
                    kernel.encode(
                        b_range.clone(),
                        scales.clone(),
                        biases.clone(),
                        zero_points.clone(),
                        codes.clone(),
                        a_scales.clone(),
                        group_sums.clone(),
                        d_range.clone(),
                        bias_range.clone(),
                        partials_range.clone(),
                        rht_range.clone(),
                        trellis.as_ref().map(|trellis| trellis.row_scales.clone()),
                        trellis.as_ref().map(|trellis| trellis.column_group_sums.clone()),
                        trellis.as_ref().map(|trellis| trellis.codebook),
                        trellis.as_ref().map(|trellis| trellis.format.code_row_bytes(k)),
                        k,
                        n,
                        m,
                        d_row_stride,
                        scale_output,
                        scale_group,
                        zero_point_output,
                        zero_point_group,
                        ab_scale,
                        soft_cap,
                        command_buffer,
                    );
                }
            },
            VkMatmulPlan::GemmFpQcom {
                row_block,
                subgroups,
                splits,
            } => {
                let a_range = a_values.expect("the baseline plans GemmFpQcom for full-precision A");
                let partials = (splits > 1)
                    .then(|| command_buffer.allocate_scratch_for_shape(&[splits * m * n], DataType::U32))
                    .transpose()?;
                let partials_range = partials.as_ref().map(VkBuffer::resolve_ref);
                let phases = if splits == 1 {
                    0..1
                } else {
                    1..3
                };
                for phase in phases {
                    let kernel = cached(&mut self.gemm_fp16_qcom, (key, phase), || {
                        GemmFp16QcomVulkanKernel::new(
                            &context,
                            key.has_scale,
                            key.has_bias,
                            key.has_soft_cap,
                            row_block,
                            subgroups,
                            phase,
                            splits,
                            key.b_layout,
                        )
                    })?;
                    kernel.encode(
                        b_range.clone(),
                        a_range.clone(),
                        d_range.clone(),
                        bias_range.clone(),
                        partials_range.clone(),
                        k,
                        n,
                        m,
                        d_row_stride,
                        ab_scale,
                        soft_cap,
                        command_buffer,
                    );
                }
            },
        }

        if let Some(factors) = ops.rht_factors.filter(|_| rht.is_none()) {
            let transform = cached(&mut self.output_rht, ops.bias.is_some(), || {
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
    let b_group_size = shape.b_group_size.map(|group| {
        if group < shape.k {
            group
        } else {
            [128, 64, 32, 16].into_iter().find(|&g| shape.k.is_multiple_of(g)).unwrap_or(group)
        }
    });
    MatmulShape {
        b_group_size,
        ..*shape
    }
}

fn precondition(condition: &'static str) -> Error {
    VkKernelError::KernelPrecondition {
        kernel: "Matmul",
        condition,
    }
    .into()
}

fn cached<K: Eq + Hash, V>(
    cache: &mut HashMap<K, V>,
    key: K,
    create: impl FnOnce() -> Result<V, Error>,
) -> Result<&V, Error> {
    Ok(match cache.entry(key) {
        Entry::Occupied(entry) => entry.into_mut(),
        Entry::Vacant(entry) => entry.insert(create()?),
    })
}
