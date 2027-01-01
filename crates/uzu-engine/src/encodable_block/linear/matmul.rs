use derive_more::Debug;
use thiserror::Error;

use crate::{
    backends::common::{
        Backend, BufferMut, BufferRef, CommandBufferEncoding,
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
    Matmul(#[source] <<B::Kernels as Kernels<B>>::MatmulKernel as MatmulKernel<B>>::Error),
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
    kernel: <B::Kernels as Kernels<B>>::MatmulKernel,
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
            WeightMatrix::load(output_dim, input_dim, weights_data_type, spec, Layout::OutputInput, weights_tree)
                .await?;
        if output_hadamard_factors.is_some() && !matches!(matrix.operand, MatmulB::Affine { .. }) {
            return Err(LinearMatmulError::UnsupportedConfiguration(
                "fused output-hadamard factors require quantized weights".into(),
            ));
        }

        let biases = load_biases(weights_data_type, output_data_type, output_dim, bias_tree).await?;

        let kernel = <B::Kernels as Kernels<B>>::MatmulKernel::new(
            context,
            weights_data_type,
            input_data_type,
            output_data_type,
        )
        .map_err(LinearMatmulError::Matmul)?;

        let weights = matrix.operand.format();
        if !kernel.supports_weights(weights, input_dim) {
            return Err(LinearMatmulError::UnsupportedConfiguration(format!(
                "no kernel for {weights:?} weights with input dim {input_dim}"
            )));
        }

        Ok(Self {
            kernel,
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
        let shape = self.shape(1, self.output_dim);
        self.matrix.optimize_weights_layout(|weights| self.kernel.optimize_weights_layout(&shape, weights, context))?;
        // Recompute in case `signed_codes` are updated.
        let shape = self.shape(1, self.output_dim);
        self.prepared_activation_format =
            self.kernel.activation_preparation(&shape, self.matrix.operand.weights_layout(), context);
        Ok(self.prepared_activation_format)
    }

    pub(super) fn encode_columns(
        &self,
        a: MatmulA<impl BufferRef<B>>,
        batch_dim: u32,
        output: &mut B::ScratchBuffer,
        column: u32,
        column_count: u32,
        row_stride: u32,
        gather: Option<MatmulGather<impl BufferRef<B>>>,
        command_buffer: &mut B::Encoder,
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
        a: MatmulA<impl BufferRef<B>>,
        batch_dim: u32,
        output_dim: u32,
        gather: Option<MatmulGather<impl BufferRef<B>>>,
        output: MatmulOutput<'_, B, impl BufferMut<B>>,
        command_buffer: &mut B::Encoder,
    ) -> Result<(), LinearEncodeError<B>> {
        self.kernel
            .encode(
                MatmulArguments {
                    a,
                    b: self.matrix.operand.as_ref(),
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

    fn shape(
        &self,
        batch: u32,
        rows: u32,
    ) -> MatmulShape {
        MatmulShape {
            m: batch,
            n: rows,
            k: self.input_dim,
            a: ActivationFormat::Bf16,
            b: self.matrix.operand.format(),
            b_transpose: true,
            b_leading_dimension: None,
            gathered: false,
            d_transform: self.d_ops().mask(),
        }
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
        command_buffer: &mut B::Encoder,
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
        self.kernel.select_activation_format(
            &self.shape(batch_dim, output_dim.unwrap_or(self.output_dim)),
            self.matrix.operand.weights_layout(),
            self.prepared_activation_format,
            context,
        )
    }
}
