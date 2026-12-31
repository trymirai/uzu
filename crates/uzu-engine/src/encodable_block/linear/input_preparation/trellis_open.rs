use std::sync::Arc;

use crate::{
    backends::common::{
        Backend, CommandBufferEncoding, Context, CpuBuffer, GlobalBufferCpuGpu, GpuBuffer, Kernels, Subbuffer,
        gpu_types::trellis_open::{COLUMN_GROUP_COUNT, MAX_DIMENSION, MAX_HADAMARD_SIZE, MIN_HADAMARD_SIZE},
        kernel::{ActivationFormat, OpenTrellisTransformKernel, matmul::MatmulA, mixing_dimension},
    },
    config::weight_matrix::AnyWeightMatrixSpec,
    data_type::DataType,
    encodable_block::{
        linear::{
            LinearBlockError, LinearInput,
            input_preparation::{InputPreparation, input_slice},
        },
        signs::{read_legacy_signs, sign_buffer},
    },
    safetensors::ParameterTree,
};

pub struct OpenTrellisPreparation<B: Backend> {
    kernel: <B::Kernels as Kernels<B>>::OpenTrellisTransformKernel,
    signs: B::GlobalGpuBuffer,
    orthogonal_factor: B::GlobalGpuBuffer,
    input_dimension: u32,
}

impl<B: Backend> OpenTrellisPreparation<B> {
    pub async fn load(
        input_dimension: u32,
        weights_data_type: DataType,
        input_data_type: DataType,
        output_data_type: DataType,
        has_biases: bool,
        spec: &AnyWeightMatrixSpec,
        weights_tree: &ParameterTree<'_, B>,
        loaded: &mut Vec<(Arc<Self>, Box<[u32]>, Box<[f32]>)>,
        context: &B::Context,
    ) -> Result<usize, LinearBlockError<B>> {
        if has_biases {
            return Err(LinearBlockError::UnsupportedConfiguration("Kronecker linear biases".into()));
        }
        if weights_data_type != DataType::BF16
            || input_data_type != DataType::BF16
            || output_data_type != DataType::BF16
        {
            return Err(LinearBlockError::UnsupportedConfiguration("Kronecker linears require BF16".into()));
        }
        let hadamard_size = input_dimension.isolate_lowest_one();
        if !(MIN_HADAMARD_SIZE..=MAX_HADAMARD_SIZE).contains(&hadamard_size) || input_dimension > MAX_DIMENSION {
            return Err(LinearBlockError::UnsupportedConfiguration(format!(
                "Kronecker rotation over {input_dimension} columns"
            )));
        }
        let trellis_weights = match spec {
            AnyWeightMatrixSpec::OutputStackSpec(stack) => {
                stack.parts.iter().all(|part| matches!(part.spec, AnyWeightMatrixSpec::QtipGaussianSpec(_)))
            },
            spec => matches!(spec, AnyWeightMatrixSpec::QtipGaussianSpec(_)),
        };
        if !trellis_weights {
            return Err(LinearBlockError::UnsupportedConfiguration("expected open trellis weights".into()));
        }
        let signs = read_legacy_signs(weights_tree, "incoherence_signs.signs", input_dimension).await?;
        let mixing_dimension = mixing_dimension(input_dimension);
        let orthogonal_factor = weights_tree
            .read_slice::<f32>("incoherence_signs.orthogonal_factor", &[mixing_dimension, mixing_dimension])
            .await?;
        if let Some(index) = loaded
            .iter()
            .position(|(_, other_signs, other_factor)| *other_signs == signs && *other_factor == orthogonal_factor)
        {
            return Ok(index);
        }
        let mut factor = context
            .create_buffer_cpu_gpu(size_of_val(orthogonal_factor.as_ref()))
            .map_err(LinearBlockError::Backend)?;
        factor.copyin(&orthogonal_factor);
        let preparation = Arc::new(Self {
            kernel: <B::Kernels as Kernels<B>>::OpenTrellisTransformKernel::new(context, input_dimension)
                .map_err(LinearBlockError::Backend)?,
            signs: sign_buffer::<B>(context, &signs).map_err(LinearBlockError::Backend)?,
            orthogonal_factor: factor.handoff().map_err(LinearBlockError::Backend)?,
            input_dimension,
        });
        let index = loaded.len();
        loaded.push((preparation, signs, orthogonal_factor));
        Ok(index)
    }

    fn transform(
        &self,
        input: Subbuffer<'_, dyn GpuBuffer<B>, false>,
        batch_dim: u32,
        command_buffer: &mut B::Encoder,
    ) -> Result<LinearInput<B>, B::Error> {
        let mut values = command_buffer.allocate_scratch_for_shape(&[batch_dim, self.input_dimension], DataType::I8)?;
        let mut column_group_sums =
            command_buffer.allocate_scratch_for_shape(&[batch_dim, COLUMN_GROUP_COUNT], DataType::F32)?;
        let mut scales = command_buffer.allocate_scratch_for_shape(&[batch_dim], DataType::F32)?;
        self.kernel.encode(
            input,
            &self.signs,
            &self.orthogonal_factor,
            &mut values,
            &mut column_group_sums,
            &mut scales,
            batch_dim,
            command_buffer,
        );
        Ok(MatmulA::OpenTrellis {
            values,
            column_group_sums,
            scales,
        })
    }
}

impl<B: Backend> InputPreparation<B> for OpenTrellisPreparation<B> {
    fn requires_full_precision(&self) -> bool {
        false
    }

    fn supports_owned_input(&self) -> bool {
        true
    }

    fn is_identity(&self) -> bool {
        false
    }

    fn fixed_format(&self) -> Option<ActivationFormat> {
        Some(ActivationFormat::OpenTrellis)
    }

    fn prepare(
        &self,
        input: Subbuffer<'_, dyn GpuBuffer<B>, false>,
        batch_dim: u32,
        _format: ActivationFormat,
        command_buffer: &mut B::Encoder,
    ) -> Result<Option<LinearInput<B>>, B::Error> {
        self.transform(input, batch_dim, command_buffer).map(Some)
    }

    fn prepare_owned(
        &self,
        input: B::ScratchBuffer,
        offset: usize,
        batch_dim: u32,
        _format: ActivationFormat,
        command_buffer: &mut B::Encoder,
    ) -> Result<LinearInput<B>, B::Error> {
        self.transform(input_slice::<B>(&input, offset), batch_dim, command_buffer)
    }
}
