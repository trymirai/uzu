use std::{
    collections::{HashMap, hash_map::Entry},
    hash::Hash,
    range::Range,
    sync::Arc,
};

use crate::{
    backends::{
        common::{
            Backend, BufferMut, BufferRef, CommandBufferEncoding, CommandBufferExecutable, Context,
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
            Error, VkBuffer, VkCommandBufferEncoding, VkContext, VkDeviceCapabilities, VkKernelError, Vulkan,
            gpu_types::gemm::GemmBLayout,
            kernel::{
                ActivationQuantizeVulkanKernel, GemmFlipSignInPlaceVulkanKernel, GemmFp16QcomVulkanKernel,
                GemmInt8K16VulkanKernel, GemmInt8NvVulkanKernel, GemmInt8QcomVulkanKernel, GemmInt8VulkanKernel,
                GemmPrepareBLayout64VulkanKernel, GemmPrepareBLayoutVulkanKernel, GemmPrepareFp16BLayout64VulkanKernel,
                GemmTensorFp16VulkanKernel, GemmTensorVulkanKernel, GemmVulkanKernel, GemvFp16QcomVulkanKernel,
                GemvInt8QcomVulkanKernel, GemvInt8VulkanKernel, GemvVulkanKernel, matmul::VkMatmulPlan,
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
    trellis: Option<TrellisFormat>,
}

#[derive(Clone, Copy)]
struct VkSlice<'a>(&'a Arc<VkBuffer>, Range<usize>);

impl<'a> VkSlice<'a> {
    fn new(buffer: impl BufferRef<Backend = Vulkan> + 'a) -> Self {
        let (buffer, range) = buffer.parts();
        let (vk, range) = VkBuffer::resolve(buffer, range);
        Self(vk, (range.start as usize..range.end as usize).into())
    }

    fn is_aligned_16(self) -> bool {
        (self.0.device_address() + self.1.start as u64).is_multiple_of(16)
    }
}

impl<'b> BufferRef for VkSlice<'b> {
    type Backend = Vulkan;
    type Buffer = Arc<VkBuffer>;

    fn size(&self) -> usize {
        self.1.iter().len()
    }

    fn parts<'a>(self) -> (&'a Arc<VkBuffer>, Range<usize>)
    where
        Self: 'a,
    {
        (self.0, self.1)
    }
}

struct VkTrellis<'a> {
    row_scales: VkSlice<'a>,
    column_group_sums: VkSlice<'a>,
    codebook: TrellisCodebook,
    format: TrellisFormat,
}

enum CachedKernel {
    Gemv(GemvVulkanKernel),
    Gemm(GemmVulkanKernel),
    GemmTensor(GemmTensorVulkanKernel),
    GemmTensorFp16(GemmTensorFp16VulkanKernel),
    GemvInt8(GemvInt8VulkanKernel),
    GemvInt8Qcom(GemvInt8QcomVulkanKernel),
    GemvFp16Qcom(GemvFp16QcomVulkanKernel),
    GemmInt8(GemmInt8VulkanKernel),
    GemmInt8Nv(GemmInt8NvVulkanKernel),
    GemmInt8K16(GemmInt8K16VulkanKernel),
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
        let vw = key.trellis.map_or(0, |t| t.vector_width);
        let tb = key.trellis.map_or(0, |t| t.transition_bits);
        let rc = key.trellis.and_then(|t| t.restart_columns).unwrap_or(0);
        Ok(match key.plan {
            VkMatmulPlan::Gemv(tile) => Self::Gemv(GemvVulkanKernel::new(
                context,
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
            )?),
            VkMatmulPlan::GemmTensor(tiling) if capabilities.contains(VkDeviceCapabilities::BF16_TENSOR_CORES) => {
                Self::GemmTensor(GemmTensorVulkanKernel::new(
                    context,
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
                )?)
            },
            VkMatmulPlan::GemmTensor(tiling) => Self::GemmTensorFp16(GemmTensorFp16VulkanKernel::new(
                context,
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
            )?),
            VkMatmulPlan::Gemm(tiling) => Self::Gemm(GemmVulkanKernel::new(
                context,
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
                let shared_words = key.plan.int8_shared_words();
                if element_fold {
                    Self::GemmInt8Nv(GemmInt8NvVulkanKernel::new(
                        context,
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
                        shared_words,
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
                } else if capabilities.contains(VkDeviceCapabilities::INT8_TENSOR_CORES_K32) {
                    Self::GemmInt8(GemmInt8VulkanKernel::new(
                        context,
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
                        shared_words,
                        key.variant,
                        splits,
                        key.b_layout,
                        simdgroups,
                        key.has_rht,
                        vw,
                        tb,
                        rc,
                    )?)
                } else {
                    Self::GemmInt8K16(GemmInt8K16VulkanKernel::new(
                        context,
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
                        shared_words,
                        key.variant,
                        splits,
                        key.b_layout,
                        simdgroups,
                        key.has_rht,
                        vw,
                        tb,
                        rc,
                    )?)
                }
            },
            VkMatmulPlan::GemmInt8Qcom {
                row_block,
                subgroups,
                splits,
            } => Self::GemmInt8Qcom(GemmInt8QcomVulkanKernel::new(
                context,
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
    kernels: HashMap<Specialization, CachedKernel>,
    output_rht: [Option<ActivationTransform<Vulkan>>; 2],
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
            kernels: HashMap::new(),
            output_rht: [None, None],
            quantize_a: HashMap::new(),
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
        if !shape.is_quant()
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
            return Ok((GemmBLayout::Tiled64, shape.signed_codes));
        }
        if VkMatmulPlan::a8_quantization(&shape, self.data_types, capabilities).is_none() {
            return Ok((GemmBLayout::RowMajor, shape.signed_codes));
        }
        let bits = shape.b_bits.expect("A8 quantization requires quantized B");
        let flip_sign =
            !shape.signed_codes && bits == 8 && !capabilities.contains(VkDeviceCapabilities::UNSIGNED_DOT_PRODUCT);
        let signed_codes = shape.signed_codes || flip_sign;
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
        let (a_values, a8_in, column_group_sums) = match a {
            MatmulA::FullPrecision {
                values,
                offset,
            } => (Some(VkSlice::new(values.subrange(offset..))), None, None),
            MatmulA::Int8Symmetric {
                values,
                scales,
                group_sums,
                ..
            } => (None, Some((VkSlice::new(values), VkSlice::new(scales), group_sums.map(VkSlice::new))), None),
            MatmulA::Trellis {
                values,
                column_group_sums,
                scales,
            } => {
                (None, Some((VkSlice::new(values), VkSlice::new(scales), None)), Some(VkSlice::new(column_group_sums)))
            },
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
            (MatmulB::Quantized(q), None) => (q.codes, Some(q), None),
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
                    row_scales: VkSlice::new(row_scales),
                    column_group_sums,
                    codebook,
                    format,
                }),
            ),
            _ => return Err(precondition("trellis A exactly with trellis B")),
        };
        let quantization_mode = match quantized.as_ref().map_or(QuantizationMode::U8, |q| q.mode) {
            QuantizationMode::I8 if shape.signed_codes => QuantizationMode::U8,
            QuantizationMode::I8 => return Err(precondition("I8 codes marked as signed")),
            QuantizationMode::U2 if shape.signed_codes => return Err(precondition("U2 codes are unsigned")),
            mode => mode,
        };
        let b_sub = VkSlice::new(b_values);
        if !b_sub.is_aligned_16()
            || !a_values.is_none_or(VkSlice::is_aligned_16)
            || !a8_in.is_none_or(|(codes, ..)| codes.is_aligned_16())
        {
            return Err(precondition("A, A8 codes and B ranges starting 16-byte aligned"));
        }
        if let Some(trellis) = &trellis {
            let format = trellis.format;
            if !VkMatmulPlan::decodes_trellis(format)
                || !k.is_multiple_of(32)
                || format.restart_columns.is_some_and(|cols| !k.is_multiple_of(cols))
            {
                return Err(precondition(
                    "trellis formats the kernel decodes, with K a multiple of 32 and of the restart block",
                ));
            }
            let weight_rows = gather.as_ref().map_or(n, |g| g.row_count);
            if u64::from(weight_rows) * u64::from(format.code_row_bytes(k)) > b_sub.size() as u64 {
                return Err(precondition("trellis codes cover every weight row"));
            }
        }
        let plan = VkMatmulPlan::baseline(&shape, b_layout, self.data_types, physical_device);
        plan.check(&shape, b_layout, self.data_types, physical_device).map_err(precondition)?;

        let scales = quantized.as_ref().map(|q| VkSlice::new(q.scales));
        let biases = quantized.as_ref().and_then(QuantizedB::biases).map(VkSlice::new);
        let zero_points = quantized.as_ref().and_then(QuantizedB::zero_points).map(VkSlice::new);
        let (scale_output, scale_group) =
            quantized.as_ref().map(|q| q.params.scale_strides()).map(|s| (s.output_stride, s.group_stride)).unzip();
        let (zero_point_output, zero_point_group) = quantized
            .as_ref()
            .filter(|q| q.zero_points().is_some())
            .map(QuantizedB::zero_point_strides)
            .map(|s| (s.output_stride, s.group_stride))
            .unzip();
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
            b_prologue: shape.b_prologue,
            quantization_mode,
            signed_codes: shape.signed_codes,
            group_size: if trellis.is_some() {
                ACTIVATION_SCALE_GROUP_SIZE
            } else {
                shape.b_group_size.unwrap_or(0)
            },
            b_layout,
            trellis: trellis.as_ref().map(|t| t.format),
        };
        let mut d = output.values;
        let bias_sub = bias.map(VkSlice::new);
        let rht_sub = rht.map(VkSlice::new);
        let gather_first_row = gather.as_ref().map(|g| g.first_row);
        let gather_row_count = gather.as_ref().map(|g| g.row_count);
        let gather_sub = gather.map(|g| VkSlice::new(g.indices));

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
            let kernel = cached(&mut self.quantize_a, quantize_key, || {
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
            None => {
                a8_scratch.as_ref().map(|(c, s, g)| (VkSlice::new(c), VkSlice::new(s), g.as_ref().map(VkSlice::new)))
            },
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
        let trellis_row_scales = trellis.as_ref().map(|t| t.row_scales);
        let trellis_col_sums = trellis.as_ref().map(|t| t.column_group_sums);
        let trellis_codebook = trellis.as_ref().map(|t| t.codebook);
        let trellis_row_bytes = trellis.as_ref().map(|t| t.format.code_row_bytes(k));

        macro_rules! encode_fp_gemm {
            ($kernel:expr) => {
                $kernel.encode(
                    b_sub,
                    scales,
                    biases,
                    zero_points,
                    a_values.expect("full-precision GEMM requires full-precision A"),
                    d.reborrow(),
                    bias_sub,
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
            };
        }
        macro_rules! encode_int8_gemv {
            ($kernel:expr) => {{
                let (codes, a_scales, group_sums) = a8.expect("A8 GEMV requires A8 operands");
                $kernel.encode(
                    b_sub,
                    scales,
                    biases,
                    zero_points,
                    codes,
                    a_scales,
                    group_sums,
                    d.reborrow(),
                    bias_sub,
                    gather_sub,
                    rht_sub,
                    trellis_row_scales,
                    trellis_col_sums,
                    trellis_codebook,
                    trellis_row_bytes,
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
                    gather_first_row,
                    gather_row_count,
                    command_buffer,
                )
            }};
        }
        macro_rules! encode_int8_gemm {
            ($kernel:expr) => {{
                let (codes, a_scales, group_sums) = a8.expect("A8 GEMM requires A8 operands");
                $kernel.encode(
                    b_sub,
                    scales,
                    biases,
                    zero_points,
                    codes,
                    a_scales,
                    group_sums,
                    d.reborrow(),
                    bias_sub,
                    partials.as_mut(),
                    rht_sub,
                    trellis_row_scales,
                    trellis_col_sums,
                    trellis_codebook,
                    trellis_row_bytes,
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
                cached(&mut self.kernels, key, || CachedKernel::new(&context, self.data_types, capabilities, key))?;
            match kernel {
                CachedKernel::Gemv(kernel) => kernel.encode(
                    b_sub,
                    scales,
                    biases,
                    zero_points,
                    a_values.expect("full-precision GEMV requires full-precision A"),
                    d.reborrow(),
                    bias_sub,
                    gather_sub,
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
                    gather_first_row,
                    gather_row_count,
                    command_buffer,
                ),
                CachedKernel::Gemm(kernel) => encode_fp_gemm!(kernel),
                CachedKernel::GemmTensor(kernel) => encode_fp_gemm!(kernel),
                CachedKernel::GemmTensorFp16(kernel) => encode_fp_gemm!(kernel),
                CachedKernel::GemvInt8(kernel) => encode_int8_gemv!(kernel),
                CachedKernel::GemvInt8Qcom(kernel) => encode_int8_gemv!(kernel),
                CachedKernel::GemvFp16Qcom(kernel) => kernel.encode(
                    b_sub,
                    a_values.expect("GemvFp16Qcom requires full-precision A"),
                    d.reborrow(),
                    bias_sub,
                    gather_sub,
                    k,
                    n,
                    m,
                    d_row_stride,
                    ab_scale,
                    soft_cap,
                    gather_first_row,
                    gather_row_count,
                    command_buffer,
                ),
                CachedKernel::GemmInt8(kernel) => encode_int8_gemm!(kernel),
                CachedKernel::GemmInt8Nv(kernel) => encode_int8_gemm!(kernel),
                CachedKernel::GemmInt8K16(kernel) => encode_int8_gemm!(kernel),
                CachedKernel::GemmInt8Qcom(kernel) => encode_int8_gemm!(kernel),
                CachedKernel::GemmFp16Qcom(kernel) => kernel.encode(
                    b_sub,
                    a_values.expect("GemmFpQcom requires full-precision A"),
                    d.reborrow(),
                    bias_sub,
                    partials.as_mut(),
                    k,
                    n,
                    m,
                    d_row_stride,
                    ab_scale,
                    soft_cap,
                    command_buffer,
                ),
            }
        }

        if let Some(factors) = ops.rht_factors.filter(|_| rht.is_none()) {
            let slot = &mut self.output_rht[usize::from(ops.bias.is_some())];
            let transform = match slot {
                Some(transform) => transform,
                None => slot.insert(ActivationTransform::output_rht(
                    context.as_ref(),
                    output_type,
                    ops.bias.map(|_| weights_type),
                    HADAMARD_TRANSFORM_BLOCK_SIZE,
                    true,
                )?),
            };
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
