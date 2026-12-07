use std::sync::Arc;

use derive_more::Debug;
use thiserror::Error;

use crate::{
    backends::common::{
        Backend, BufferMut, BufferRef, CommandBuffer, CommandBufferEncoding,
        gpu_types::hadamard_order::HADAMARD_TRANSFORM_BLOCK_SIZE,
        kernel::{
            GatedNormalizationPrepare, Kernels, NormalizationKernel, activation_transform::ACTIVATION_SCALE_GROUP_SIZE,
        },
    },
    config::normalization::{NormalizationConfig, UpcastMode},
    data_type::DataType,
    encodable_block::linear::InputRhtParameters,
    safetensors::{ParameterLoaderError, ParameterTree},
    utils::size_for_shape::size_for_shape,
};

// This was used a lot previously, but is now only used in weaver and confidence heads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShortcutMode {
    None,
    Copy,
    Add,
}

#[derive(Debug, Error)]
pub enum NormalizationNewError<B: Backend> {
    #[error("Backend error: {0}")]
    Backend(#[source] B::Error),
    #[error("Parameter loading error: {0}")]
    Parameter(#[from] ParameterLoaderError<B>),
}

pub struct Normalization<B: Backend> {
    epsilon: f32,
    scale_offset: Option<f32>,
    scales: Option<B::GlobalGpuBuffer>,
    biases: Option<B::GlobalGpuBuffer>,
    element_count: u32,
    mixture_size: u32,
    hadamard_factors: Option<Arc<B::GlobalGpuBuffer>>,
    input_data_type: DataType,
    output_data_type: DataType,
    kernel: <B::Kernels as Kernels>::NormalizationKernel,
    gated_add_kernel: Option<<B::Kernels as Kernels>::NormalizationKernel>,
    gated_prepare_eligible: bool,
    gated_prepare_kernel: Option<Box<dyn GatedNormalizationPrepare<Backend = B>>>,
}

impl<B: Backend> Normalization<B> {
    pub async fn new(
        element_count: u32,
        input_data_type: DataType,
        output_data_type: DataType,
        hadamard_factors: Option<InputRhtParameters<B>>,
        shortcut_mode: ShortcutMode,
        config: &NormalizationConfig,
        parameter_tree: &ParameterTree<'_, B>,
        context: &B::Context,
    ) -> Result<Self, NormalizationNewError<B>> {
        Self::new_mixture(
            None,
            false,
            element_count,
            input_data_type,
            output_data_type,
            hadamard_factors,
            shortcut_mode,
            config,
            parameter_tree,
            context,
        )
        .await
    }

    pub async fn new_mixture(
        mixture_size: Option<u32>,
        allow_gated_add: bool,
        element_count: u32,
        input_data_type: DataType,
        output_data_type: DataType,
        hadamard_factors: Option<InputRhtParameters<B>>,
        shortcut_mode: ShortcutMode,
        config: &NormalizationConfig,
        parameter_tree: &ParameterTree<'_, B>,
        context: &B::Context,
    ) -> Result<Self, NormalizationNewError<B>> {
        let gated_prepare_eligible = allow_gated_add
            && mixture_size == Some(4)
            && element_count == 2048
            && input_data_type == DataType::BF16
            && output_data_type == DataType::BF16
            && hadamard_factors.is_none()
            && shortcut_mode == ShortcutMode::None
            && matches!(config.upcast_mode, UpcastMode::FullLayer)
            && !config.subtract_mean
            && config.has_scale
            && !config.has_biases;
        let (hadamard_size, hadamard_factors) = hadamard_factors.map(|rht| (rht.hadamard_size, rht.signs)).unzip();
        assert!(element_count.is_multiple_of(4), "normalization width ({element_count}) must be a multiple of 4");
        let affine_shape: &[u32] = if let Some(mixture_size) = mixture_size {
            &[mixture_size, element_count]
        } else {
            &[element_count]
        };
        let (copy_to_shortcut, residual_add) = match shortcut_mode {
            ShortcutMode::None => (false, false),
            ShortcutMode::Copy => (true, false),
            ShortcutMode::Add => (true, true),
        };

        let scales = if config.has_scale {
            Some(parameter_tree.read_buffer("scales", affine_shape, DataType::F32).await?)
        } else {
            None
        };
        let biases = if config.has_biases {
            Some(parameter_tree.read_buffer("biases", affine_shape, DataType::F32).await?)
        } else {
            None
        };

        let new_kernel = |copy_to_shortcut, residual_add, gated_add| {
            <B::Kernels as Kernels>::NormalizationKernel::new(
                context,
                input_data_type,
                DataType::F32,
                output_data_type,
                DataType::F32,
                false,
                config.subtract_mean,
                config.upcast_mode == UpcastMode::FullLayer,
                copy_to_shortcut,
                residual_add,
                gated_add,
                hadamard_factors.is_some(),
                hadamard_size.unwrap_or(HADAMARD_TRANSFORM_BLOCK_SIZE),
                biases.is_some(),
                scales.is_some(),
            )
            .map_err(NormalizationNewError::Backend)
        };
        let kernel = new_kernel(copy_to_shortcut, residual_add, false)?;
        let gated_add_kernel = if allow_gated_add {
            assert!(mixture_size.is_some());
            Some(new_kernel(true, true, true)?)
        } else {
            None
        };

        Ok(Self {
            epsilon: config.epsilon,
            scale_offset: config.scale_offset,
            scales,
            biases,
            element_count,
            mixture_size: mixture_size.unwrap_or(1),
            hadamard_factors,
            input_data_type,
            output_data_type,
            kernel,
            gated_add_kernel,
            gated_prepare_eligible,
            gated_prepare_kernel: None,
        })
    }

    pub(in crate::encodable_block) fn enable_gated_reader_prepare(
        &mut self,
        context: &B::Context,
    ) -> Result<(), B::Error> {
        if self.gated_prepare_eligible {
            self.gated_prepare_kernel = B::Kernels::new_gated_normalization_prepare(context)?;
        }
        Ok(())
    }

    pub fn encode(
        &self,
        input: impl BufferRef<Backend = B>,
        row_offset: u32,
        row_count: u32,
        shortcut: Option<impl BufferMut<Backend = B>>,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<B::ScratchBuffer, B::Error> {
        debug_assert!(row_offset.is_multiple_of(self.mixture_size));
        let row_size = size_for_shape(&[self.element_count], self.input_data_type);
        let row_offset_bytes = row_offset as usize * row_size;
        let shortcut = shortcut.map(|shortcut| shortcut.subrange_mut(row_offset_bytes..));
        let mut output =
            command_buffer.allocate_scratch_for_shape(&[row_count, self.element_count], self.output_data_type)?;
        self.kernel.encode(
            Some(input.subrange(row_offset_bytes..)),
            self.scales.as_ref(),
            self.biases.as_ref(),
            &mut output,
            shortcut,
            None::<&B::GlobalGpuBuffer>,
            self.hadamard_factors.as_deref(),
            row_count,
            self.element_count,
            self.epsilon,
            self.scale_offset.unwrap_or(0.0),
            self.mixture_size,
            command_buffer,
        );

        Ok(output)
    }

    /// Adds a pending gated residual update into the mixture rows before normalizing them.
    pub fn encode_gated_add(
        &self,
        update: impl BufferRef<Backend = B>,
        injection_logits: impl BufferRef<Backend = B>,
        streams: impl BufferMut<Backend = B>,
        row_count: u32,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<B::ScratchBuffer, B::Error> {
        let mut output =
            command_buffer.allocate_scratch_for_shape(&[row_count, self.element_count], self.output_data_type)?;
        self.gated_add_kernel.as_ref().expect("gated add requires a mixture normalization").encode(
            Some(update),
            self.scales.as_ref(),
            self.biases.as_ref(),
            &mut output,
            Some(streams),
            Some(injection_logits),
            self.hadamard_factors.as_deref(),
            row_count,
            self.element_count,
            self.epsilon,
            self.scale_offset.unwrap_or(0.0),
            self.mixture_size,
            command_buffer,
        );

        Ok(output)
    }

    pub(in crate::encodable_block) fn encode_gated_add_prepare(
        &self,
        update: &B::ScratchBuffer,
        injection_logits: &B::ScratchBuffer,
        streams: &mut B::ScratchBuffer,
        signs: &B::GlobalGpuBuffer,
        row_count: u32,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<Option<(B::ScratchBuffer, B::ScratchBuffer, B::ScratchBuffer)>, B::Error> {
        let (Some(kernel), Some(gains)) = (self.gated_prepare_kernel.as_ref(), self.scales.as_ref()) else {
            return Ok(None);
        };
        debug_assert!(row_count.is_multiple_of(self.mixture_size));
        let mut normalized =
            command_buffer.allocate_scratch_for_shape(&[row_count, self.element_count], self.output_data_type)?;
        let mut codes = command_buffer.allocate_scratch_for_shape(&[row_count, self.element_count], DataType::I8)?;
        let mut scales = command_buffer.allocate_scratch_for_shape(
            &[row_count, self.element_count / ACTIVATION_SCALE_GROUP_SIZE],
            DataType::F32,
        )?;
        kernel.encode(
            update,
            gains,
            signs,
            &mut normalized,
            &mut codes,
            &mut scales,
            streams,
            injection_logits,
            self.epsilon,
            self.scale_offset.unwrap_or(0.0),
            row_count,
            command_buffer,
        );
        Ok(Some((normalized, codes, scales)))
    }
}
