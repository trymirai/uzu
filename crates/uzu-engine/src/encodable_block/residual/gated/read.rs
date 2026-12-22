use std::sync::Arc;

use crate::{
    backends::common::{
        Backend, BufferMut, BufferRef, CommandBufferEncoding, Kernels,
        gpu_types::gated_residual::{GatedResidualReadWeights, GatedResidualWeightsFormat},
        kernel::gated_residual::{GatedResidualPendingWrite, GatedResidualReadKernel},
    },
    config::{
        normalization::{NormalizationConfig, UpcastMode},
        residual::gated::GatedResidualConfig,
        weight_matrix::{
            AnyWeightMatrixSpec, Layout,
            full_precision_spec::FullPrecisionSpec,
            hybrid_spec::{
                AnyIncoherenceProcessorSpec, HadamardSpec, HybridSpec, IncoherenceProcessingMode, PackedHadamardSpec,
            },
            int_spec::IntSpec,
        },
    },
    data_type::DataType,
    encodable_block::{
        linear::{InputRhtParameters, LinearBlockError},
        residual::{ResidualEncodeError, ResidualNewError},
        signs::load_legacy_signs,
    },
    safetensors::ParameterTree,
};

struct GatedProjection<B: Backend> {
    format: GatedResidualWeightsFormat,
    weights: B::GlobalGpuBuffer,
    scales: Option<B::GlobalGpuBuffer>,
    input_signs: Option<B::GlobalGpuBuffer>,
    output_signs: Option<B::GlobalGpuBuffer>,
}

impl<B: Backend> GatedProjection<B> {
    async fn load(
        tree: &ParameterTree<'_, B>,
        out_dim: u32,
        in_dim: u32,
        context: &B::Context,
    ) -> Result<Self, ResidualNewError<B>> {
        match tree.metadata::<AnyWeightMatrixSpec>("spec")? {
            AnyWeightMatrixSpec::FullPrecisionSpec(FullPrecisionSpec {
                ty: _,
                layout: Layout::OutputInput,
            }) => Ok(Self {
                format: GatedResidualWeightsFormat::Bf16,
                weights: tree.read_buffer("weights", &[out_dim, in_dim], DataType::BF16).await?,
                scales: None,
                input_signs: None,
                output_signs: None,
            }),
            AnyWeightMatrixSpec::HybridSpec(HybridSpec {
                ty: _,
                quantization_spec,
                adapter_spec: None,
                incoherence_spec:
                    Some(
                        incoherence @ (AnyIncoherenceProcessorSpec::HadamardSpec(HadamardSpec {
                            ty: _,
                            block_size: 32,
                            processing_mode: IncoherenceProcessingMode::InputOutput,
                        })
                        | AnyIncoherenceProcessorSpec::PackedHadamardSpec(PackedHadamardSpec {
                            ty: _,
                            block_size: 32,
                            input_block_size: None,
                            processing_mode: IncoherenceProcessingMode::InputOutput,
                        })),
                    ),
            }) if matches!(
                quantization_spec.as_ref(),
                AnyWeightMatrixSpec::IntSpec(IntSpec {
                    ty: _,
                    bits: 8,
                    group_size: 64,
                    is_symmetric: true,
                    layout: Layout::OutputInput,
                })
            ) =>
            {
                let packed = matches!(incoherence, AnyIncoherenceProcessorSpec::PackedHadamardSpec(_));
                let quantized = tree.subtree("quantized");
                let signs = tree.subtree("incoherence_signs");
                let input_signs = if packed {
                    signs.read_buffer("input_signs", &[in_dim / 32], DataType::U32).await?
                } else {
                    load_legacy_signs(&signs, "input_signs", in_dim, context).await?
                };
                let output_signs = if packed {
                    signs.read_buffer("output_signs", &[out_dim / 32], DataType::U32).await?
                } else {
                    load_legacy_signs(&signs, "output_signs", out_dim, context).await?
                };
                Ok(Self {
                    format: GatedResidualWeightsFormat::Int8H32,
                    weights: quantized.read_buffer("weights", &[out_dim, in_dim], DataType::U8).await?,
                    scales: Some(
                        quantized.read_buffer("scales", &[in_dim.div_ceil(64), out_dim], DataType::BF16).await?,
                    ),
                    input_signs: Some(input_signs),
                    output_signs: Some(output_signs),
                })
            },
            spec => Err(LinearBlockError::UnsupportedConfiguration(format!(
                "gated residual projection must be BF16 or int8 g64 symmetric + H32 input_output, got {spec:?}"
            ))
            .into()),
        }
    }
}

pub struct GatedResidualRead<B: Backend> {
    model_dim: u32,
    stream_count: u32,
    norm_scales: B::GlobalGpuBuffer,
    down: GatedProjection<B>,
    up: GatedProjection<B>,
    write_weights: Option<B::GlobalGpuBuffer>,
    output_rht_signs: Option<Arc<B::GlobalGpuBuffer>>,
    kernel: <B::Kernels as Kernels<B>>::GatedResidualReadKernel,
}

impl<B: Backend> GatedResidualRead<B> {
    pub async fn new(
        model_dim: u32,
        config: &GatedResidualConfig,
        output_rht: Option<InputRhtParameters<B>>,
        read_tree: &ParameterTree<'_, B>,
        write_tree: Option<&ParameterTree<'_, B>>,
        context: &B::Context,
    ) -> Result<Self, ResidualNewError<B>> {
        let NormalizationConfig {
            epsilon: norm_epsilon,
            scale_offset: norm_scale_offset,
            upcast_mode: UpcastMode::FullLayer,
            subtract_mean: false,
            has_scale: true,
            has_biases: false,
        } = config.norm_config
        else {
            return Err(LinearBlockError::UnsupportedConfiguration(format!(
                "unsupported gated residual norm_config: {:?}",
                config.norm_config
            ))
            .into());
        };

        let stream_count = config.stream_count;
        let low_rank_dim = config.low_rank_dim;
        if !model_dim.is_multiple_of(64) || !low_rank_dim.is_multiple_of(64) || stream_count > 8 {
            return Err(LinearBlockError::UnsupportedConfiguration(format!(
                "unsupported gated residual shape: model_dim={model_dim}, low_rank_dim={low_rank_dim}, stream_count={stream_count}"
            ))
            .into());
        }
        let stream_dim = stream_count * model_dim;

        let norm_scales =
            read_tree.subtree("norm").read_buffer("scales", &[stream_count, model_dim], DataType::F32).await?;
        let mut down = GatedProjection::load(
            &read_tree.subtree("down_projection").subtree("weights"),
            low_rank_dim,
            stream_dim,
            context,
        )
        .await?;
        let mut up = GatedProjection::load(
            &read_tree.subtree("up_projection").subtree("weights"),
            stream_dim,
            low_rank_dim,
            context,
        )
        .await?;
        if down.format != up.format {
            return Err(LinearBlockError::UnsupportedConfiguration(format!(
                "gated residual down ({:?}) and up ({:?}) formats must match",
                down.format, up.format
            ))
            .into());
        }

        let write_weights = if let Some(write_tree) = write_tree {
            let weights = write_tree.subtree("weights");
            let AnyWeightMatrixSpec::FullPrecisionSpec(FullPrecisionSpec {
                ty: _,
                layout: Layout::OutputInput,
            }) = weights.metadata::<AnyWeightMatrixSpec>("spec")?
            else {
                return Err(LinearBlockError::UnsupportedConfiguration(
                    "gated residual write weights must be BF16".into(),
                )
                .into());
            };
            Some(weights.read_buffer("weights", &[stream_count, stream_dim], DataType::BF16).await?)
        } else {
            None
        };
        let output_rht_signs = match output_rht {
            Some(InputRhtParameters {
                hadamard_size: 32,
                signs,
            }) => Some(signs),
            Some(rht) => {
                return Err(LinearBlockError::UnsupportedConfiguration(format!(
                    "unsupported gated residual output RHT size: {}",
                    rht.hadamard_size
                ))
                .into());
            },
            None => None,
        };

        let kernel = <B::Kernels as Kernels<B>>::GatedResidualReadKernel::new(
            context,
            model_dim,
            stream_count,
            low_rank_dim,
            norm_epsilon,
            norm_scale_offset.unwrap_or(0.0),
            write_weights.is_some(),
            output_rht_signs.is_some(),
            down.format,
        )
        .map_err(ResidualNewError::Backend)?;
        kernel.prepare_weights(&mut down.weights, &mut up.weights, context).await.map_err(ResidualNewError::Backend)?;

        Ok(Self {
            model_dim,
            stream_count,
            norm_scales,
            down,
            up,
            write_weights,
            output_rht_signs,
            kernel,
        })
    }

    pub fn encode(
        &self,
        stream: impl BufferMut<B>,
        pending_write: Option<GatedResidualPendingWrite<impl BufferRef<B>, impl BufferRef<B>>>,
        batch_dim: u32,
        command_buffer: &mut B::Encoder,
    ) -> Result<(B::ScratchBuffer, Option<B::ScratchBuffer>), ResidualEncodeError<B>> {
        let mut output = command_buffer
            .allocate_scratch_for_shape(&[batch_dim, self.model_dim], DataType::BF16)
            .map_err(ResidualEncodeError::Backend)?;
        let mut write_gates = self
            .write_weights
            .is_some()
            .then(|| command_buffer.allocate_scratch_for_shape(&[batch_dim, self.stream_count], DataType::F32))
            .transpose()
            .map_err(ResidualEncodeError::Backend)?;
        let weights = GatedResidualReadWeights {
            norm_scales: &self.norm_scales,
            down_weights: &self.down.weights,
            down_scales: self.down.scales.as_ref(),
            down_input_signs: self.down.input_signs.as_ref(),
            down_output_signs: self.down.output_signs.as_ref(),
            up_weights: &self.up.weights,
            up_scales: self.up.scales.as_ref(),
            up_input_signs: self.up.input_signs.as_ref(),
            up_output_signs: self.up.output_signs.as_ref(),
            write_weights: self.write_weights.as_ref(),
            output_rht_signs: self.output_rht_signs.as_deref(),
        };
        self.kernel
            .encode(stream, pending_write, batch_dim, weights, &mut output, write_gates.as_mut(), command_buffer)
            .map_err(ResidualEncodeError::Backend)?;
        Ok((output, write_gates))
    }
}
