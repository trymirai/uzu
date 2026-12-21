use std::sync::Arc;

use crate::{
    backends::common::{
        Backend, BufferRef, CommandBufferEncoding, Context, CpuBuffer, Encoder, GlobalBufferCpuGpu, Kernels,
        gpu_types::trellis_open::{COLUMN_GROUP_COUNT, MAX_DIMENSION, MAX_HADAMARD_SIZE, MIN_HADAMARD_SIZE},
        kernel::{OpenTrellisTransformKernel, matmul::MatmulA, mixing_dimension},
    },
    config::weight_matrix::AnyWeightMatrixSpec,
    data_type::DataType,
    encodable_block::{
        linear::{LinearBlockError, LinearInput},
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
    ) -> Result<Arc<Self>, LinearBlockError<B>> {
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
        if let Some((preparation, ..)) = loaded
            .iter()
            .find(|(_, other_signs, other_factor)| *other_signs == signs && *other_factor == orthogonal_factor)
        {
            return Ok(Arc::clone(preparation));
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
        loaded.push((Arc::clone(&preparation), signs, orthogonal_factor));
        Ok(preparation)
    }

    pub fn prepare(
        &self,
        input: impl BufferRef<B>,
        batch_dim: u32,
        command_buffer: &mut Encoder<B>,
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
