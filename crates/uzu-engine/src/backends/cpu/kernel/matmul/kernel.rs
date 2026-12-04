use crate::{
    backends::{
        common::{
            Backend, BufferMut, BufferRef, CpuBuffer, Kernels,
            gpu_types::{hadamard_order::HADAMARD_TRANSFORM_BLOCK_SIZE, quantization::QuantizationMode},
            kernel::{
                ActivationTransform, TensorAddBiasKernel,
                matmul::{Int8CodeLayout, MatmulA, MatmulArguments, MatmulKernel, MatmulOutput},
            },
        },
        cpu::{
            Cpu,
            buffer::CpuBufferExt,
            command_buffer::CpuCommandBufferEncoding,
            context::CpuContext,
            kernel::matmul::{
                MatmulCpuError,
                reference::{WeightData, load, store},
            },
        },
    },
    data_type::DataType,
    utils::pointers::{SendPtr, SendPtrMut},
};

#[derive(Clone, Copy)]
enum AData {
    FullPrecision(SendPtr<u8>),
    Int8 {
        values: SendPtr<u8>,
        scales: SendPtr<u8>,
        group_size: usize,
        code_layout: Int8CodeLayout,
    },
}

impl AData {
    unsafe fn decode(
        self,
        m: usize,
        k: usize,
        input_data_type: DataType,
    ) -> Vec<f32> {
        let mut out = Vec::with_capacity(m * k);
        match self {
            Self::FullPrecision(ptr) => {
                for index in 0..m * k {
                    out.push(unsafe { load(ptr.as_ptr(), input_data_type, index) });
                }
            },
            Self::Int8 {
                values,
                scales,
                group_size,
                code_layout,
            } => {
                let groups = k.div_ceil(group_size);
                for row in 0..m {
                    let values_row = unsafe { (values.as_ptr() as *const i8).add(row * k) };
                    for group in 0..groups {
                        let scale = unsafe { *(scales.as_ptr() as *const f32).add(row * groups + group) };
                        let start = group * group_size;
                        let end = (start + group_size).min(k);
                        for inner in start..end {
                            let q = unsafe { *values_row.add(code_layout.index(inner)) } as f32;
                            out.push(q * scale);
                        }
                    }
                }
            },
        }
        out
    }
}

fn int8_a_data(
    values: impl BufferRef<Backend = Cpu>,
    scales: impl BufferRef<Backend = Cpu>,
    group_size: usize,
    code_layout: Int8CodeLayout,
) -> AData {
    let (values, values_range) = values.parts();
    let (scales, scales_range) = scales.parts();
    AData::Int8 {
        values: SendPtr(values.cpu_address().as_ptr().cast::<u8>().cast_const().wrapping_byte_add(values_range.start)),
        scales: SendPtr(scales.cpu_address().as_ptr().cast::<u8>().cast_const().wrapping_byte_add(scales_range.start)),
        group_size,
        code_layout,
    }
}

pub struct MatmulCpuKernel {
    weights_data_type: DataType,
    input_data_type: DataType,
    output_data_type: DataType,
    output_rht: ActivationTransform<Cpu>,
    bias_add: <<Cpu as Backend>::Kernels as Kernels>::TensorAddBiasKernel,
}

impl MatmulKernel for MatmulCpuKernel {
    type Backend = Cpu;
    type Error = MatmulCpuError;
    type WeightsLayout = ();

    fn new(
        context: &CpuContext,
        weights_data_type: DataType,
        input_data_type: DataType,
        output_data_type: DataType,
    ) -> Result<Self, Self::Error> {
        for data_type in [weights_data_type, input_data_type, output_data_type] {
            if !matches!(data_type, DataType::BF16 | DataType::F32) {
                return Err(MatmulCpuError::UnsupportedDataType(data_type));
            }
        }
        let output_rht =
            ActivationTransform::output_rht(context, output_data_type, None, HADAMARD_TRANSFORM_BLOCK_SIZE, true)?;
        let bias_add = <<Cpu as Backend>::Kernels as Kernels>::TensorAddBiasKernel::new(
            context,
            output_data_type,
            weights_data_type,
            true,
        )?;
        Ok(Self {
            weights_data_type,
            input_data_type,
            output_data_type,
            output_rht,
            bias_add,
        })
    }

    fn encode(
        &mut self,
        arguments: MatmulArguments<
            '_,
            Cpu,
            impl BufferRef<Backend = Cpu>,
            impl BufferRef<Backend = Cpu>,
            impl BufferMut<Backend = Cpu>,
            impl BufferRef<Backend = Cpu>,
        >,
        command_buffer: &mut CpuCommandBufferEncoding,
    ) -> Result<(), Self::Error> {
        let MatmulArguments {
            a,
            b,
            b_leading_dimension,
            b_transpose,
            output,
            m,
            n,
            k,
            gather,
            ..
        } = arguments;
        let row_stride = output.checked_row_stride(n)? as usize;
        let MatmulOutput {
            values: mut d,
            ops,
            ..
        } = output;
        let output_scale = ops.ab_scale;
        let bias_buffer = ops.bias;
        let post_rht = ops.rht_factors;
        let soft_cap = ops.soft_cap;

        let m_u = m as usize;
        let n_u = n as usize;
        let k_u = k as usize;

        let a_data = match a {
            MatmulA::FullPrecision {
                values,
                offset,
            } => {
                let (values, range) = values.parts();
                let byte_offset = range.start + offset;
                AData::FullPrecision(SendPtr(
                    values.cpu_address().as_ptr().cast::<u8>().cast_const().wrapping_byte_add(byte_offset),
                ))
            },
            MatmulA::Int8Symmetric {
                values,
                scales,
                group_sums: _,
                quantization,
            } => {
                let a_group_size = quantization.scale_group_size();
                let code_layout = quantization.code_layout();
                let compatible = matches!(a_group_size, 32 | 64 | 128)
                    && k.is_multiple_of(a_group_size)
                    && b.quantized().is_some_and(|quantized| {
                        matches!(quantized.mode, QuantizationMode::U2 | QuantizationMode::U4 | QuantizationMode::U8)
                            && (quantized.params.is_per_row() || matches!(quantized.group_size, 32 | 64 | 128))
                    });
                if !compatible {
                    return Err(MatmulCpuError::IncompatibleA {
                        path: "CpuMatmul",
                        reason: "symmetric int8 activations require a supported 32/64/128 activation and weight group",
                    });
                }
                int8_a_data(values, scales, a_group_size as usize, code_layout)
            },
            // Trellis activations carry one scale per row, so the whole K row is one group.
            MatmulA::Trellis {
                values,
                scales,
                ..
            } => int8_a_data(values, scales, k_u, Int8CodeLayout::Sequential),
            MatmulA::PackedHalf {
                ..
            } => {
                return Err(MatmulCpuError::UnsupportedLayout {
                    path: "CpuMatmul",
                });
            },
        };
        let bias_ptr = bias_buffer.map(|bias| SendPtr(bias.cpu_ptr().as_ptr().cast::<u8>().cast_const()));
        let gather_window = gather.map(|gather| {
            let (indices, range) = gather.indices.parts();
            (
                SendPtr(indices.cpu_address().as_ptr().cast::<u32>().cast_const().wrapping_byte_add(range.start)),
                gather.first_row as usize,
                gather.row_count as usize,
            )
        });
        let (d_buffer, d_range) = d.reborrow().parts();
        let d_ptr = SendPtrMut(d_buffer.cpu_address().as_ptr().cast::<u8>().wrapping_byte_add(d_range.start));

        let weight_data = WeightData::from_b(b, b_leading_dimension, b_transpose, k_u, n_u)?;

        let weights_data_type = self.weights_data_type;
        let input_data_type = self.input_data_type;
        let output_data_type = self.output_data_type;
        let bias_after_rht = post_rht.is_some();
        command_buffer.push_command(move || {
            let a_rows = unsafe { a_data.decode(m_u, k_u, input_data_type) };
            let mut b_row = vec![0.0f32; k_u];
            let mut cached_b_col = None;
            unsafe {
                for col in 0..n_u {
                    for row in 0..m_u {
                        // Gather remaps output column `col` to B-row `gather_indices[row * n + col] - first_row`.
                        let b_col = match gather_window {
                            Some((indices, first_row, row_count)) => {
                                let gathered_row = *indices.as_ptr().add(row * n_u + col) as usize;
                                let b_col = gathered_row.wrapping_sub(first_row);
                                if b_col >= row_count {
                                    continue;
                                }
                                b_col
                            },
                            None => col,
                        };
                        if cached_b_col != Some(b_col) {
                            weight_data.decode_column(b_col, k_u, weights_data_type, &mut b_row);
                            cached_b_col = Some(b_col);
                        }
                        let a_row = &a_rows[row * k_u..(row + 1) * k_u];
                        let mut accumulator = 0.0f32;
                        for (&a_value, &b_value) in a_row.iter().zip(&b_row) {
                            accumulator += a_value * b_value;
                        }

                        let output_index = row * row_stride + col;
                        let mut value = output_scale * accumulator;
                        if !bias_after_rht && let Some(bias) = bias_ptr {
                            value += load(bias.as_ptr(), weights_data_type, col);
                        }
                        if let Some(cap) = soft_cap {
                            value = cap * (value / cap).tanh();
                        }
                        store(d_ptr.as_ptr(), output_data_type, output_index, value);
                    }
                }
            }
        });

        if let Some(factors) = post_rht {
            self.output_rht.encode_fp_in_place(d.reborrow(), Some(factors), None, m, n, command_buffer);
            if let Some(bias) = bias_buffer {
                let output_length = m.checked_mul(n).expect("matmul output length must fit in u32");
                self.bias_add.encode(
                    None::<&<Cpu as Backend>::ScratchBuffer>,
                    bias,
                    d,
                    n,
                    output_length,
                    command_buffer,
                );
            }
        }

        Ok(())
    }
}
