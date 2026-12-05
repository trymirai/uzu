use derive_more::Debug;
use parking_lot::Mutex;
use thiserror::Error;

use crate::{
    backends::common::{
        Backend, BufferMut, BufferRef, CommandBuffer, CommandBufferEncoding,
        kernel::{
            Kernels,
            matmul::{
                ActivationFormat, MatmulA, MatmulArguments, MatmulB, MatmulDOps, MatmulGather, MatmulKernel,
                MatmulOutput, MatmulShape,
            },
        },
    },
    config::weight_matrix::{AnyWeightMatrixSpec, Layout},
    data_type::DataType,
    encodable_block::{
        linear::{Linear, LinearEncodeError, LinearInput},
        weight_matrix::{WeightMatrix, WeightMatrixError},
    },
    safetensors::{ParameterLoaderError, ParameterTree},
};

#[derive(Debug, Error)]
pub enum LinearMatmulError<B: Backend> {
    #[error("Backend error: {0}")]
    BackendError(#[source] B::Error),
    #[error("Matmul error: {0}")]
    Matmul(#[source] <<B::Kernels as Kernels>::MatmulKernel as MatmulKernel>::Error),
    #[error("Parameter loading error: {0}")]
    ParameterError(#[from] ParameterLoaderError<B>),
    #[error("Weight matrix error: {0}")]
    WeightMatrix(#[from] WeightMatrixError<B>),
    #[error("Unsupported data type: {0:?}")]
    UnsupportedDataType(DataType),
    #[error("Unsupported linear matmul configuration: {0}")]
    UnsupportedConfiguration(String),
}

pub struct LinearMatmul<B: Backend> {
    kernel: Mutex<<B::Kernels as Kernels>::MatmulKernel>,
    matrix: WeightMatrix<B>,
    biases: Option<B::GlobalGpuBuffer>,
    output_hadamard_factors: Option<B::GlobalGpuBuffer>,
    input_dim: u32,
    output_dim: u32,
    output_data_type: DataType,
    prepared_activation_format: ActivationFormat,
}

async fn load_biases<B: Backend>(
    weights_data_type: DataType,
    output_data_type: DataType,
    output_dim: u32,
    parameter_tree: Option<&ParameterTree<'_, B>>,
) -> Result<Option<B::GlobalGpuBuffer>, LinearMatmulError<B>> {
    if parameter_tree.is_some() && weights_data_type != output_data_type {
        return Err(LinearMatmulError::UnsupportedConfiguration(format!(
            "mixed precision linear with biases is not supported: weights={weights_data_type:?}, output={output_data_type:?}",
        )));
    }
    Ok(if let Some(tree) = parameter_tree {
        Some(tree.read_buffer("biases", &[output_dim], weights_data_type).await?)
    } else {
        None
    })
}

impl<B: Backend> LinearMatmul<B> {
    pub async fn load(
        input_dim: u32,
        output_dim: u32,
        weights_data_type: DataType,
        input_data_type: DataType,
        output_data_type: DataType,
        spec: AnyWeightMatrixSpec,
        output_hadamard_factors: Option<B::GlobalGpuBuffer>,
        weights_tree: &ParameterTree<'_, B>,
        bias_tree: Option<&ParameterTree<'_, B>>,
        context: &B::Context,
    ) -> Result<Self, LinearMatmulError<B>> {
        for data_type in [weights_data_type, input_data_type, output_data_type] {
            Self::ensure_data_type_supported(data_type)?;
        }

        let matrix =
            WeightMatrix::load(None, output_dim, input_dim, weights_data_type, spec, Layout::OutputInput, weights_tree)
                .await?;
        if output_hadamard_factors.is_some() && matrix.matmul_b().quantized().is_none() {
            return Err(LinearMatmulError::UnsupportedConfiguration(
                "fused output-hadamard factors require quantized weights".into(),
            ));
        }

        let biases = load_biases(weights_data_type, output_data_type, output_dim, bias_tree).await?;

        let kernel =
            <B::Kernels as Kernels>::MatmulKernel::new(context, weights_data_type, input_data_type, output_data_type)
                .map_err(LinearMatmulError::Matmul)?;

        Ok(Self {
            kernel: Mutex::new(kernel),
            matrix,
            biases,
            output_hadamard_factors,
            input_dim,
            output_dim,
            output_data_type,
            prepared_activation_format: ActivationFormat::Bf16,
        })
    }

    pub(super) fn prepare_activation(
        &mut self,
        context: &B::Context,
    ) -> Result<ActivationFormat, B::Error> {
        {
            let shape = self.matmul_shape(1, ActivationFormat::Bf16);
            let kernel = self.kernel.lock();
            self.matrix.optimize_weights_layout(|weights| kernel.optimize_weights_layout(&shape, weights, context))?;
        }
        let shape = self.matmul_shape(1, ActivationFormat::Bf16);
        self.prepared_activation_format =
            self.kernel.lock().activation_preparation(&shape, self.matmul_b().weights_layout(), context);
        Ok(self.prepared_activation_format)
    }

    pub(super) fn encode_columns(
        &self,
        a: MatmulA<impl BufferRef<Backend = B>>,
        batch_dim: u32,
        output: &mut B::ScratchBuffer,
        column: u32,
        column_count: u32,
        row_stride: u32,
        gather: Option<MatmulGather<impl BufferRef<Backend = B>>>,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<(), LinearEncodeError<B>> {
        let element = self.output_data_type.size_in_bytes();
        let first_byte = column as usize * element;
        let written_bytes = ((batch_dim as usize - 1) * row_stride as usize + column_count as usize) * element;
        let output = MatmulOutput {
            values: output.subrange_mut(first_byte..first_byte + written_bytes),
            row_stride: Some(row_stride),
            ops: self.d_ops(),
        };
        self.encode_output(a, batch_dim, column_count, gather, output, command_buffer)
    }

    fn encode_output(
        &self,
        a: MatmulA<impl BufferRef<Backend = B>>,
        batch_dim: u32,
        output_dim: u32,
        gather: Option<MatmulGather<impl BufferRef<Backend = B>>>,
        output: MatmulOutput<'_, B, impl BufferMut<Backend = B>>,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<(), LinearEncodeError<B>> {
        if self.matmul_b().is_trellis() && !matches!(a, MatmulA::Trellis { .. }) {
            return Err(LinearEncodeError::UnsupportedInput("Trellis weights require Kronecker-prepared input"));
        }
        self.kernel
            .lock()
            .encode(
                MatmulArguments {
                    a,
                    b: self.matmul_b(),
                    b_leading_dimension: None,
                    b_transpose: true,
                    output,
                    gather,
                    m: batch_dim,
                    n: output_dim,
                    k: self.input_dim,
                },
                command_buffer,
            )
            .map_err(LinearEncodeError::Matmul)
    }

    /// `Linear::encode_input` through `MatmulKernel::encode_unreduced`: the output, or the partial sums of a K split
    /// with the output left unwritten.
    pub(super) fn encode_unreduced(
        &self,
        a: MatmulA<impl BufferRef<Backend = B>>,
        batch_dim: u32,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<(B::ScratchBuffer, Option<(B::ScratchBuffer, u32)>), LinearEncodeError<B>> {
        let mut output = command_buffer
            .allocate_scratch_for_shape(&[batch_dim, self.output_dim], self.output_data_type)
            .map_err(LinearEncodeError::Backend)?;
        let partials = self
            .kernel
            .lock()
            .encode_unreduced(
                MatmulArguments {
                    a,
                    b: self.matmul_b(),
                    b_leading_dimension: None,
                    b_transpose: true,
                    output: MatmulOutput::new(&mut output, self.d_ops()),
                    gather: None::<MatmulGather<&B::ScratchBuffer>>,
                    m: batch_dim,
                    n: self.output_dim,
                    k: self.input_dim,
                },
                command_buffer,
            )
            .map_err(LinearEncodeError::Matmul)?;
        Ok((output, partials))
    }

    fn matmul_shape(
        &self,
        batch_dim: u32,
        a: ActivationFormat,
    ) -> MatmulShape {
        let b = self.matmul_b();
        MatmulShape {
            m: batch_dim,
            n: self.output_dim,
            k: self.input_dim,
            b_transpose: true,
            b_leading_dimension: None,
            b_prologue: b.b_prologue(),
            b_is_trellis: b.is_trellis(),
            b_bits: b.bits_per_b(),
            b_group_size: b.group_size(),
            signed_codes: b.signed_codes(),
            a,
            gathered: false,
            params_layout: b.quant_params_layout(),
            d_transform: self.d_ops().mask(),
        }
    }

    fn matmul_b(&self) -> MatmulB<&B::GlobalGpuBuffer> {
        self.matrix.matmul_b()
    }

    fn d_ops(&self) -> MatmulDOps<'_, B> {
        MatmulDOps {
            bias: self.biases.as_ref(),
            rht_factors: self.output_hadamard_factors.as_ref(),
            ..MatmulDOps::none()
        }
    }

    fn ensure_data_type_supported(data_type: DataType) -> Result<(), LinearMatmulError<B>> {
        if matches!(data_type, DataType::BF16 | DataType::F32) {
            Ok(())
        } else {
            Err(LinearMatmulError::UnsupportedDataType(data_type))
        }
    }
}

impl<B: Backend> Linear<B> for LinearMatmul<B> {
    fn encode_input(
        &self,
        input: LinearInput<B>,
        batch_dim: u32,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<B::ScratchBuffer, LinearEncodeError<B>> {
        let mut output = command_buffer
            .allocate_scratch_for_shape(&[batch_dim, self.output_dim], self.output_data_type)
            .map_err(LinearEncodeError::Backend)?;
        self.encode_output(
            input.as_ref(),
            batch_dim,
            self.output_dim,
            None::<MatmulGather<&B::ScratchBuffer>>,
            MatmulOutput::new(&mut output, self.d_ops()),
            command_buffer,
        )?;
        Ok(output)
    }

    fn select_activation_format(
        &self,
        batch_dim: u32,
        output_dim: Option<u32>,
        context: &B::Context,
    ) -> ActivationFormat {
        let mut shape = self.matmul_shape(batch_dim, ActivationFormat::Bf16);
        shape.n = output_dim.unwrap_or(self.output_dim);
        self.kernel.lock().select_activation_format(
            &shape,
            self.matmul_b().weights_layout(),
            self.prepared_activation_format,
            context,
        )
    }
}
