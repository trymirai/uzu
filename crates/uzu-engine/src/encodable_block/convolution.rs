use derive_more::Debug;
use thiserror::Error;

use crate::{
    backends::common::{
        Backend, BufferMut, BufferRef, CommandBufferEncoding, Context, CpuBuffer, Encoder, GlobalBufferCpuGpu,
        GpuBuffer,
        kernel::{Kernels, SeparableCausalConvKernel, StatefulCausalConvAdvanceKernel, StatefulCausalConvKernel},
    },
    config::token_mixer::convolutions::SeparableCausalConvConfig,
    data_type::DataType,
    safetensors::{ParameterLoaderError, ParameterTree},
    utils::size_for_shape::size_for_shape,
};

#[derive(Debug, Error)]
pub enum ConvolutionNewError<B: Backend> {
    #[error("Backend error: {0}")]
    Backend(#[source] B::Error),
    #[error("Parameter loading error: {0}")]
    Parameter(#[from] ParameterLoaderError<B>),
    #[error("Causal convolution kernel size {0} leaves no history")]
    KernelSizeWithoutHistory(u32),
}

pub struct SeparableCausalConv<B: Backend> {
    model_dim: u32,
    data_type: DataType,
    weights: B::GlobalGpuBuffer,
    biases: Option<B::GlobalGpuBuffer>,
    kernel: <B::Kernels as Kernels<B>>::SeparableCausalConvKernel,
}

impl<B: Backend> SeparableCausalConv<B> {
    pub async fn new(
        model_dim: u32,
        kernel_size: u32,
        group_size: u32,
        data_type: DataType,
        config: &SeparableCausalConvConfig,
        parameter_tree: &ParameterTree<'_, B>,
        context: &B::Context,
    ) -> Result<Self, ConvolutionNewError<B>> {
        assert!(model_dim.is_multiple_of(4));
        assert!(group_size.is_multiple_of(4));
        assert!(model_dim.is_multiple_of(group_size));
        assert_eq!(data_type, DataType::BF16, "SeparableCausalConv only supports BF16");

        let weights = parameter_tree.read_buffer("weights", &[model_dim, kernel_size], DataType::BF16).await?;

        let biases = if config.has_biases {
            Some(parameter_tree.read_buffer("biases", &[model_dim], DataType::BF16).await?)
        } else {
            None
        };

        let kernel = <B::Kernels as Kernels<B>>::SeparableCausalConvKernel::new(
            context,
            data_type,
            model_dim,
            kernel_size,
            group_size,
            config.has_biases,
        )
        .map_err(ConvolutionNewError::Backend)?;

        Ok(Self {
            model_dim,
            data_type,
            weights,
            biases,
            kernel,
        })
    }

    pub fn encode(
        &self,
        input: impl BufferRef<B>,
        coefficient_deltas: impl BufferRef<B>,
        coefficient_row_stride: u32,
        coefficient_column_offset: u32,
        sequence_length: u32,
        command_buffer: &mut Encoder<B>,
    ) -> Result<B::ScratchBuffer, B::Error> {
        let mut output =
            command_buffer.allocate_scratch_for_shape(&[sequence_length, self.model_dim], self.data_type)?;
        let coefficients_offset_bytes = size_for_shape(&[coefficient_column_offset], self.data_type);
        self.kernel.encode(
            input,
            coefficient_deltas.subrange(coefficients_offset_bytes..),
            &self.weights,
            self.biases.as_ref(),
            &mut output,
            sequence_length,
            coefficient_row_stride,
            command_buffer,
        );

        Ok(output)
    }
}

pub struct StatefulCausalConv<B: Backend> {
    channels: u32,
    kernel_size: u32,
    weights: B::GlobalGpuBuffer,
    biases: Option<B::GlobalGpuBuffer>,
    conv: <B::Kernels as Kernels<B>>::StatefulCausalConvKernel,
    advance: <B::Kernels as Kernels<B>>::StatefulCausalConvAdvanceKernel,
}

impl<B: Backend> StatefulCausalConv<B> {
    pub async fn new(
        channels: u32,
        kernel_size: u32,
        tap_group_size: Option<u32>,
        data_type: DataType,
        has_biases: bool,
        parameter_tree: &ParameterTree<'_, B>,
        context: &B::Context,
    ) -> Result<Self, ConvolutionNewError<B>> {
        if kernel_size < 2 {
            return Err(ConvolutionNewError::KernelSizeWithoutHistory(kernel_size));
        }
        let weights = parameter_tree.read_buffer("weights", &[channels, kernel_size], DataType::F32).await?;
        let biases = if has_biases {
            Some(parameter_tree.read_buffer("biases", &[channels], DataType::F32).await?)
        } else {
            None
        };
        Ok(Self {
            channels,
            kernel_size,
            weights,
            biases,
            conv: <B::Kernels as Kernels<B>>::StatefulCausalConvKernel::new(
                context,
                data_type,
                channels,
                kernel_size,
                tap_group_size.is_some(),
                tap_group_size,
                has_biases,
            )
            .map_err(ConvolutionNewError::Backend)?,
            advance: <B::Kernels as Kernels<B>>::StatefulCausalConvAdvanceKernel::new(
                context,
                data_type,
                channels,
                kernel_size,
            )
            .map_err(ConvolutionNewError::Backend)?,
        })
    }

    pub fn channels(&self) -> u32 {
        self.channels
    }

    pub fn create_tail(
        &self,
        context: &B::Context,
    ) -> Result<B::GlobalGpuBuffer, B::Error> {
        let mut tail =
            context.create_buffer_cpu_gpu(size_for_shape(&[self.kernel_size - 1, self.channels], DataType::F32))?;
        tail.as_slice_mut::<u8>().fill(0);
        tail.handoff()
    }

    pub fn encode(
        &self,
        input: impl BufferRef<B>,
        input_row_stride: u32,
        taps: Option<(impl BufferRef<B>, u32)>,
        tail: Option<&mut B::GlobalGpuBuffer>,
        output: impl BufferMut<B>,
        output_row_stride: u32,
        row_count: u32,
        command_buffer: &mut Encoder<B>,
    ) -> Result<(), B::Error> {
        let mut empty_tail;
        let conv_tail: &dyn GpuBuffer<B> = match &tail {
            Some(tail) => &**tail,
            None => {
                empty_tail =
                    command_buffer.allocate_scratch_for_shape(&[self.kernel_size - 1, self.channels], DataType::F32)?;
                command_buffer.encode_fill(&mut empty_tail, 0);
                &empty_tail
            },
        };
        let (taps, taps_row_stride) = taps.unzip();
        self.conv.encode(
            input,
            taps,
            &self.weights,
            self.biases.as_ref(),
            conv_tail,
            output,
            row_count,
            input_row_stride,
            taps_row_stride,
            output_row_stride,
            command_buffer,
        );
        if let Some(tail) = tail {
            self.advance.encode(tail, input, row_count, input_row_stride, command_buffer);
        }
        Ok(())
    }
}
