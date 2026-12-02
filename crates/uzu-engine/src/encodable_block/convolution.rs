use derive_more::Debug;
use thiserror::Error;

use crate::{
    backends::common::{
        Backend, Buffer, BufferMut, BufferRef, CommandBufferEncoding, Context, CpuBuffer, GlobalBufferCpuGpu,
        GpuBuffer,
        kernel::{Kernels, SeparableCausalConvKernel, StatefulCausalConvKernel},
    },
    config::token_mixer::convolutions::SeparableCausalConvConfig,
    data_type::DataType,
    encodable_block::batch_topology::BatchTopology,
    model_state::{StateError, StateTransfer},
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
        command_buffer: &mut B::Encoder,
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

pub struct CausalConvState<B: Backend> {
    tail: B::GlobalGpuBuffer,
    node_states: Option<B::ScratchBuffer>,
}

impl<B: Backend> CausalConvState<B> {
    pub(crate) fn transfer(
        &mut self,
        transfer: &mut StateTransfer<B>,
    ) -> Result<(), StateError<B>> {
        let size = self.tail.size();
        transfer.snapshot(&mut self.tail, size)?;
        if transfer.restoring() {
            self.node_states = None;
        }
        Ok(())
    }

    pub fn encode_accept(
        &mut self,
        batch_dim: &BatchTopology<B>,
        accepted_indices: &[u32],
        command_buffer: &mut B::Encoder,
    ) {
        let Some(node_states) = self.node_states.take() else {
            assert!(
                accepted_indices.iter().copied().eq(0..batch_dim.size()),
                "causal convolutions only accept a whole flat suffix"
            );
            return;
        };
        let accepted = *accepted_indices.last().expect("causal convolution accepted no rows") as usize;
        let tail_size = self.tail.size();
        command_buffer
            .encode_copy(node_states.subrange(accepted * tail_size..(accepted + 1) * tail_size), &mut self.tail);
    }
}

pub struct StatefulCausalConv<B: Backend> {
    pub channels: u32,
    kernel_size: u32,
    weights: B::GlobalGpuBuffer,
    biases: Option<B::GlobalGpuBuffer>,
    conv: <B::Kernels as Kernels<B>>::StatefulCausalConvKernel,
    conv_trie: <B::Kernels as Kernels<B>>::StatefulCausalConvKernel,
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
        let conv = |has_trie| {
            <B::Kernels as Kernels<B>>::StatefulCausalConvKernel::new(
                context,
                data_type,
                channels,
                kernel_size,
                tap_group_size.is_some(),
                tap_group_size,
                has_biases,
                has_trie,
            )
            .map_err(ConvolutionNewError::Backend)
        };
        Ok(Self {
            channels,
            kernel_size,
            weights,
            biases,
            conv: conv(false)?,
            conv_trie: conv(true)?,
        })
    }

    pub fn create_state(
        &self,
        context: &B::Context,
    ) -> Result<CausalConvState<B>, B::Error> {
        let mut tail =
            context.create_buffer_cpu_gpu(size_for_shape(&[self.kernel_size - 1, self.channels], DataType::F32))?;
        tail.as_slice_mut::<u8>().fill(0);
        Ok(CausalConvState {
            tail: tail.handoff()?,
            node_states: None,
        })
    }

    pub fn encode(
        &self,
        input: impl BufferRef<B>,
        input_row_stride: u32,
        taps: Option<(impl BufferRef<B>, u32)>,
        mut state: Option<&mut CausalConvState<B>>,
        output: impl BufferMut<B>,
        output_row_stride: u32,
        batch_dim: &BatchTopology<B>,
        command_buffer: &mut B::Encoder,
    ) -> Result<(), B::Error> {
        let row_count = batch_dim.size();
        let trie = batch_dim.nodes();
        let history = self.kernel_size - 1;
        let mut node_states = trie
            .map(|_| command_buffer.allocate_scratch_for_shape(&[row_count, history, self.channels], DataType::F32))
            .transpose()?;
        let mut empty_tail;
        let tail: &mut dyn GpuBuffer<B> = match state.as_deref_mut() {
            Some(state) => &mut state.tail,
            None => {
                assert!(trie.is_none(), "trie causal convolutions need a state to accept into");
                empty_tail = command_buffer.allocate_scratch_for_shape(&[history, self.channels], DataType::F32)?;
                command_buffer.encode_fill(&mut empty_tail, 0);
                &mut empty_tail
            },
        };
        let (taps, taps_row_stride) = taps.unzip();
        let conv = if trie.is_some() {
            &self.conv_trie
        } else {
            &self.conv
        };
        conv.encode(
            input,
            taps,
            &self.weights,
            self.biases.as_ref(),
            tail,
            trie,
            node_states.as_mut(),
            output,
            row_count,
            input_row_stride,
            taps_row_stride,
            output_row_stride,
            command_buffer,
        );
        if let Some(state) = state {
            state.node_states = node_states;
        }
        Ok(())
    }
}
