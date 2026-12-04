use std::sync::Arc;

use derive_more::Debug;
use thiserror::Error;

use crate::{
    backends::common::{
        Backend, BufferMut, BufferRef, CommandBuffer, CommandBufferEncoding,
        gpu_types::hadamard_order::HADAMARD_TRANSFORM_BLOCK_SIZE,
        kernel::{
            ActivationQuantization, Kernels, NormalizationKernel, activation_transform::ACTIVATION_SCALE_GROUP_SIZE,
            matmul::MatmulA,
        },
    },
    config::normalization::{NormalizationConfig, UpcastMode},
    data_type::DataType,
    encodable_block::linear::{InputRhtParameters, LinearInput},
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
    dots_gated_add_kernel: Option<<B::Kernels as Kernels>::NormalizationKernel>,
    /// The injection weights (`[4, 4 * element_count]`) and the kernels that also write each row's partial injection
    /// dots, indexed by whether a pending update gated by such dots is added first.
    injection_dot_kernels: Option<(B::GlobalGpuBuffer, [<B::Kernels as Kernels>::NormalizationKernel; 2])>,
    /// With injection dots, those kernels also write the next linear's int8 input, rotated by these signs.
    prepared_input: Option<(InputRhtParameters<B>, ActivationQuantization)>,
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
            None,
            None,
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

    /// A mixture norm also supports [`Self::encode_gated_add`], and with `injection_weights` (a mixture of 4)
    /// [`Self::encode_injection_dots`].
    pub async fn new_mixture(
        mixture_size: Option<u32>,
        injection_weights: Option<B::GlobalGpuBuffer>,
        prepared_input: Option<(InputRhtParameters<B>, ActivationQuantization)>,
        element_count: u32,
        input_data_type: DataType,
        output_data_type: DataType,
        hadamard_factors: Option<InputRhtParameters<B>>,
        shortcut_mode: ShortcutMode,
        config: &NormalizationConfig,
        parameter_tree: &ParameterTree<'_, B>,
        context: &B::Context,
    ) -> Result<Self, NormalizationNewError<B>> {
        let (hadamard_size, hadamard_factors) = hadamard_factors.map(|rht| (rht.hadamard_size, rht.signs)).unzip();
        assert!(element_count.is_multiple_of(4), "normalization width ({element_count}) must be a multiple of 4");
        assert!(
            prepared_input.is_none() || element_count.is_multiple_of(ACTIVATION_SCALE_GROUP_SIZE),
            "a prepared input rotates and quantizes whole simdgroups"
        );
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

        let new_kernel = |copy_to_shortcut, residual_add, gated_add, injection_dot: bool, gate_from_dots| {
            let prepared = prepared_input.as_ref().filter(|_| injection_dot);
            let quantization = prepared.map(|(_, quantization)| *quantization);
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
                injection_dot,
                gate_from_dots,
                hadamard_factors.is_some() || prepared.is_some(),
                prepared.map(|(rht, _)| rht.hadamard_size).or(hadamard_size).unwrap_or(HADAMARD_TRANSFORM_BLOCK_SIZE),
                biases.is_some(),
                scales.is_some(),
                prepared.is_some(),
                quantization.is_some_and(|quantization| quantization.code_layout().is_grouped_by_nibble()),
                quantization.and_then(|quantization| quantization.sum_group_size()).unwrap_or(0),
            )
            .map_err(NormalizationNewError::Backend)
        };
        let kernel = new_kernel(copy_to_shortcut, residual_add, false, false, false)?;
        let gated_add_kernel = mixture_size.map(|_| new_kernel(true, true, true, false, false)).transpose()?;
        let dots_gated_add_kernel = mixture_size.map(|_| new_kernel(true, true, true, false, true)).transpose()?;
        let injection_dot_kernels = match injection_weights {
            Some(weights) => Some((
                weights,
                [
                    new_kernel(copy_to_shortcut, residual_add, false, true, false)?,
                    new_kernel(true, true, true, true, true)?,
                ],
            )),
            None => None,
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
            dots_gated_add_kernel,
            prepared_input,
            injection_dot_kernels,
        })
    }

    pub fn encode(
        &self,
        input: impl BufferRef<Backend = B>,
        row_offset: u32,
        row_count: u32,
        shortcut: Option<impl BufferMut<Backend = B>>,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<B::ScratchBuffer, B::Error> {
        let row_offset_bytes = self.row_offset_bytes(row_offset);
        self.encode_rows(
            &self.kernel,
            input.subrange(row_offset_bytes..),
            None::<(&B::ScratchBuffer, bool)>,
            shortcut.map(|shortcut| shortcut.subrange_mut(row_offset_bytes..)),
            None,
            None,
            row_count,
            command_buffer,
        )
    }

    /// Adds `2 * sigmoid(injection_logit / mixture_size) * update` into `streams` in place (the pending
    /// `GatedResidualUpdate`), then normalizes them. `update` has one row per mixture. With `from_dots` the logits are
    /// given as the partial injection dots of [`Self::encode_injection_dots`].
    pub fn encode_gated_add(
        &self,
        update: impl BufferRef<Backend = B>,
        injection_logits: impl BufferRef<Backend = B>,
        from_dots: bool,
        streams: impl BufferMut<Backend = B>,
        row_offset: u32,
        row_count: u32,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<B::ScratchBuffer, B::Error> {
        let row_offset_bytes = self.row_offset_bytes(row_offset);
        let (kernel, logit_bytes) = if from_dots {
            (&self.dots_gated_add_kernel, self.injection_dot_simdgroups() as usize * 4 * DataType::F32.size_in_bytes())
        } else {
            (&self.gated_add_kernel, self.input_data_type.size_in_bytes())
        };
        self.encode_rows(
            kernel.as_ref().expect("gated add needs a mixture norm"),
            update.subrange(row_offset_bytes / self.mixture_size as usize..),
            Some((injection_logits.subrange(row_offset as usize * logit_bytes..), from_dots)),
            Some(streams.subrange_mut(row_offset_bytes..)),
            None,
            None,
            row_count,
            command_buffer,
        )
    }

    /// Normalizes all rows of `streams` and returns each row's partial injection dots (`[row_count, simdgroups, 4]` f32,
    /// summed by the next gated add). With `pending` (`update`, its partial dots) it first adds that gated update into
    /// `streams` in place, as [`Self::encode_gated_add`] does.
    /// With a prepared input it also returns the next linear's int8 input (one row per mixture).
    pub fn encode_injection_dots(
        &self,
        streams: &mut B::ScratchBuffer,
        pending: Option<(&B::ScratchBuffer, &B::ScratchBuffer)>,
        row_count: u32,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<(B::ScratchBuffer, B::ScratchBuffer, Option<LinearInput<B>>), B::Error> {
        let (weights, kernels) = self.injection_dot_kernels.as_ref().expect("injection dots need injection weights");
        let mut dots = command_buffer
            .allocate_scratch_for_shape(&[row_count, self.injection_dot_simdgroups(), 4], DataType::F32)?;
        let mut prepared = self
            .prepared_input
            .as_ref()
            .map(|(_, quantization)| {
                quantization.allocate::<B>(
                    row_count / self.mixture_size,
                    self.mixture_size * self.element_count,
                    command_buffer,
                )
            })
            .transpose()?;
        let output = match pending {
            Some((update, update_dots)) => self.encode_rows(
                &kernels[1],
                update,
                Some((update_dots, true)),
                Some(streams),
                Some((weights, &mut dots)),
                prepared.as_mut(),
                row_count,
                command_buffer,
            ),
            None => self.encode_rows(
                &kernels[0],
                &*streams,
                None::<(&B::ScratchBuffer, bool)>,
                None::<&mut B::ScratchBuffer>,
                Some((weights, &mut dots)),
                prepared.as_mut(),
                row_count,
                command_buffer,
            ),
        }?;
        Ok((output, dots, prepared))
    }

    pub fn has_injection_dots(&self) -> bool {
        self.injection_dot_kernels.is_some()
    }

    /// The kernel writes one float4 of partial dots per simdgroup that holds columns (1024 threads, 4 columns each).
    fn injection_dot_simdgroups(&self) -> u32 {
        self.element_count.min(1024 * 4).div_ceil(32 * 4)
    }

    fn row_offset_bytes(
        &self,
        row_offset: u32,
    ) -> usize {
        debug_assert!(row_offset.is_multiple_of(self.mixture_size));
        row_offset as usize * size_for_shape(&[self.element_count], self.input_data_type)
    }

    fn encode_rows(
        &self,
        kernel: &<B::Kernels as Kernels>::NormalizationKernel,
        input: impl BufferRef<Backend = B>,
        logits: Option<(impl BufferRef<Backend = B>, bool)>,
        shortcut: Option<impl BufferMut<Backend = B>>,
        injection_dots: Option<(&B::GlobalGpuBuffer, &mut B::ScratchBuffer)>,
        prepared: Option<&mut LinearInput<B>>,
        row_count: u32,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<B::ScratchBuffer, B::Error> {
        let (codes, scales, group_sums) = match prepared {
            Some(MatmulA::Int8Symmetric {
                values,
                scales,
                group_sums,
                ..
            }) => (Some(values), Some(scales), group_sums.as_mut()),
            _ => (None, None, None),
        };
        // A prepared input is rotated by its linear's signs; the output then stays unrotated.
        let factors = match &self.prepared_input {
            Some((rht, _)) if codes.is_some() => Some(&*rht.signs),
            _ => self.hadamard_factors.as_deref(),
        };
        let mut output =
            command_buffer.allocate_scratch_for_shape(&[row_count, self.element_count], self.output_data_type)?;
        let (weights, dots) = injection_dots.unzip();
        let (injection_logits, update_dots) = match logits {
            Some((dots, true)) => (None, Some(dots)),
            logits => (logits.map(|(logits, _)| logits), None),
        };
        kernel.encode(
            Some(input),
            self.scales.as_ref(),
            self.biases.as_ref(),
            &mut output,
            shortcut,
            injection_logits,
            update_dots,
            weights,
            dots,
            codes,
            scales,
            group_sums,
            factors,
            row_count,
            self.element_count,
            self.epsilon,
            self.scale_offset.unwrap_or(0.0),
            self.mixture_size,
            command_buffer,
        );

        Ok(output)
    }
}
