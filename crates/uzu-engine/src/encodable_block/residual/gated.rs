use std::sync::Arc;

use super::{ResidualEncodeError, ResidualNewError, ResidualStream, SublayerInput, encode_pre_norm};
use crate::{
    backends::common::{
        Backend, Buffer, BufferRef, CommandBuffer, CommandBufferEncoding, Kernels,
        gpu_types::gated_residual::GatedResidualReadWeights,
        kernel::{
            GatedResidualExpandKernel, GatedResidualLowRankActivationKernel, GatedResidualMixKernel,
            GatedResidualUpdateKernel, PoolingMeanKernel, gated_residual::GatedResidualReadKernel, matmul::MatmulA,
        },
    },
    config::{
        normalization::UpcastMode,
        residual::gated::GatedResidualConfig,
        weight_matrix::{AnyWeightMatrixSpec, Layout},
    },
    data_type::DataType,
    encodable_block::{
        linear::{
            InputAccess, InputPreparationMode, InputRhtParameters, Linear, LinearBlockError, OutputBasis, OutputRows,
            OutputStack,
        },
        normalization::{Normalization, ShortcutMode},
    },
    safetensors::ParameterTree,
    utils::maybe_owned::MaybeOwned,
};

fn is_bf16_output_input(spec: &AnyWeightMatrixSpec) -> bool {
    matches!(spec, AnyWeightMatrixSpec::FullPrecisionSpec(full) if full.layout == Layout::OutputInput)
}

struct FusedGatedRead<B: Backend> {
    model_dim: u32,
    stream_count: u32,
    kernel: <B::Kernels as Kernels>::GatedResidualReadKernel,
    norm_scales: B::GlobalGpuBuffer,
    down_weights: B::GlobalGpuBuffer,
    up_weights: B::GlobalGpuBuffer,
    injection_weights: Option<B::GlobalGpuBuffer>,
    mix_rht_signs: Option<Arc<B::GlobalGpuBuffer>>,
}

impl<B: Backend> FusedGatedRead<B> {
    async fn try_new(
        model_dim: u32,
        config: &GatedResidualConfig,
        input_rht: Option<&InputRhtParameters<B>>,
        reader_tree: &ParameterTree<'_, B>,
        injection_tree: Option<&ParameterTree<'_, B>>,
        context: &B::Context,
    ) -> Result<Option<Self>, ResidualNewError<B>> {
        let norm = &config.norm_config;
        if !norm.has_scale || norm.has_biases || norm.subtract_mean || norm.upcast_mode != UpcastMode::FullLayer {
            return Ok(None);
        }
        if let Some(rht) = input_rht
            && rht.hadamard_size != 32
        {
            return Ok(None);
        }
        let down_weights_tree = reader_tree.subtree("down_projection").subtree("weights");
        let up_weights_tree = reader_tree.subtree("up_projection").subtree("weights");
        let down_spec = down_weights_tree.metadata::<AnyWeightMatrixSpec>("spec").map_err(LinearBlockError::from)?;
        let up_spec = up_weights_tree.metadata::<AnyWeightMatrixSpec>("spec").map_err(LinearBlockError::from)?;
        if !is_bf16_output_input(&down_spec) || !is_bf16_output_input(&up_spec) {
            return Ok(None);
        }
        if let Some(inj_tree) = injection_tree {
            let inj_spec =
                inj_tree.subtree("weights").metadata::<AnyWeightMatrixSpec>("spec").map_err(LinearBlockError::from)?;
            if !is_bf16_output_input(&inj_spec) {
                return Ok(None);
            }
        }

        if !<B::Kernels as Kernels>::GatedResidualReadKernel::supported(
            context,
            model_dim,
            config.stream_count,
            config.low_rank_dim,
        )
        .map_err(ResidualNewError::Backend)?
        {
            return Ok(None);
        }

        let kernel = <B::Kernels as Kernels>::GatedResidualReadKernel::new(
            context,
            model_dim,
            config.stream_count,
            config.low_rank_dim,
            injection_tree.is_some(),
            input_rht.is_some(),
            norm.epsilon,
            norm.scale_offset.unwrap_or(0.0),
        )
        .map_err(ResidualNewError::Backend)?;

        let stream_dim = config.stream_count * model_dim;
        let norm_scales =
            reader_tree.subtree("norm").read_buffer("scales", &[config.stream_count, model_dim], DataType::F32).await?;
        let mut down_weights =
            down_weights_tree.read_buffer("weights", &[config.low_rank_dim, stream_dim], DataType::BF16).await?;
        let mut up_weights =
            up_weights_tree.read_buffer("weights", &[stream_dim, config.low_rank_dim], DataType::BF16).await?;
        let injection_weights = match injection_tree {
            Some(tree) => Some(
                tree.subtree("weights")
                    .read_buffer("weights", &[config.stream_count, stream_dim], DataType::BF16)
                    .await?,
            ),
            None => None,
        };
        kernel.prepare_weights(&mut down_weights, &mut up_weights, context).await.map_err(ResidualNewError::Backend)?;

        Ok(Some(Self {
            model_dim,
            stream_count: config.stream_count,
            kernel,
            norm_scales,
            down_weights,
            up_weights,
            injection_weights,
            mix_rht_signs: input_rht.map(|rht| rht.signs.clone()),
        }))
    }

    fn encode(
        &self,
        stream: impl BufferRef<Backend = B>,
        row_offset: u32,
        row_count: u32,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<(B::ScratchBuffer, Option<B::ScratchBuffer>), ResidualEncodeError<B>> {
        let mut mixed = command_buffer
            .allocate_scratch_for_shape(&[row_count, self.model_dim], DataType::BF16)
            .map_err(ResidualEncodeError::Backend)?;
        let mut injection = self
            .injection_weights
            .as_ref()
            .map(|_| {
                command_buffer
                    .allocate_scratch_for_shape(&[row_count, self.stream_count], DataType::BF16)
                    .map_err(ResidualEncodeError::Backend)
            })
            .transpose()?;

        let weights = GatedResidualReadWeights {
            norm_scales: &self.norm_scales,
            down_weights: &self.down_weights,
            up_weights: &self.up_weights,
            injection_weights: self.injection_weights.as_ref(),
            mix_rht_signs: self.mix_rht_signs.as_deref(),
        };

        self.kernel
            .encode(stream, weights, &mut mixed, injection.as_mut(), row_offset, row_count, command_buffer)
            .map_err(ResidualEncodeError::Backend)?;

        Ok((mixed, injection))
    }
}

struct GatedStreamReader<B: Backend> {
    model_dim: u32,
    stream_count: u32,
    low_rank_dim: u32,
    norm: Normalization<B>,
    down_projection: OutputStack<B>,
    up_projection: Box<dyn Linear<B>>,
    low_rank_activation: <B::Kernels as Kernels>::GatedResidualLowRankActivationKernel,
    mix: <B::Kernels as Kernels>::GatedResidualMixKernel,
    rht_signs: Option<Arc<B::GlobalGpuBuffer>>,
}

impl<B: Backend> GatedStreamReader<B> {
    async fn new(
        model_dim: u32,
        data_type: DataType,
        config: &GatedResidualConfig,
        input_rht: Option<InputRhtParameters<B>>,
        parameter_tree: &ParameterTree<'_, B>,
        context: &B::Context,
    ) -> Result<Self, ResidualNewError<B>> {
        if data_type != DataType::BF16 {
            return Err(ResidualNewError::UnsupportedDataType {
                residual: "Gated residual",
                data_type,
            });
        }
        let stream_dim = config.stream_count * model_dim;
        let norm = Normalization::new_mixture(
            Some(config.stream_count),
            model_dim,
            data_type,
            data_type,
            None,
            ShortcutMode::None,
            &config.norm_config,
            &parameter_tree.subtree("norm"),
            context,
        )
        .await?;
        let down_tree = parameter_tree.subtree("down_projection").subtree("weights");
        let (down_projection, _) = OutputStack::load(
            stream_dim,
            config.low_rank_dim,
            data_type,
            data_type,
            data_type,
            down_tree.metadata("spec").map_err(LinearBlockError::from)?,
            &down_tree,
            None,
            InputPreparationMode::InLinear,
            InputAccess::Preserve,
            OutputBasis::Original,
            context,
        )
        .await?;
        let up_projection = <dyn Linear<B>>::new(
            config.low_rank_dim,
            stream_dim,
            data_type,
            false,
            &parameter_tree.subtree("up_projection"),
            context,
        )
        .await?;

        let (hadamard_size, rht_signs) = input_rht.map(|rht| (rht.hadamard_size, rht.signs)).unzip();
        Ok(Self {
            model_dim,
            stream_count: config.stream_count,
            low_rank_dim: config.low_rank_dim,
            norm,
            down_projection,
            up_projection,
            low_rank_activation: <B::Kernels as Kernels>::GatedResidualLowRankActivationKernel::new(context, data_type)
                .map_err(ResidualNewError::Backend)?,
            mix: <B::Kernels as Kernels>::GatedResidualMixKernel::new(context, data_type, hadamard_size.unwrap_or(0))
                .map_err(ResidualNewError::Backend)?,
            rht_signs,
        })
    }

    /// Returns the normalized streams (`[row_count, stream_count, model_dim]`) and their mix (`[row_count, model_dim]`).
    fn encode(
        &self,
        stream: impl BufferRef<Backend = B>,
        row_offset: u32,
        row_count: u32,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<(B::ScratchBuffer, B::ScratchBuffer), ResidualEncodeError<B>> {
        let normalized = self
            .norm
            .encode(
                stream,
                row_offset * self.stream_count,
                row_count * self.stream_count,
                None::<&mut B::ScratchBuffer>,
                command_buffer,
            )
            .map_err(ResidualEncodeError::Backend)?;

        let mut low_rank = self.down_projection.encode_input(
            MatmulA::full_precision(&normalized),
            row_count,
            OutputRows::<&B::ScratchBuffer>::Prefix(self.low_rank_dim),
            command_buffer,
        )?;

        self.low_rank_activation.encode(
            &mut low_rank,
            self.stream_count,
            row_count * self.low_rank_dim,
            command_buffer,
        );
        let mix_logits = self.up_projection.encode(low_rank, row_count, command_buffer)?;

        let mut mixed = command_buffer
            .allocate_scratch(normalized.size() / self.stream_count as usize)
            .map_err(ResidualEncodeError::Backend)?;
        self.mix.encode(
            &normalized,
            &mix_logits,
            self.rht_signs.as_deref(),
            &mut mixed,
            self.model_dim,
            self.stream_count,
            row_count * self.model_dim,
            command_buffer,
        );

        Ok((normalized, mixed))
    }
}

enum GatedConnectionRead<B: Backend> {
    Fused(FusedGatedRead<B>),
    Unfused {
        reader: GatedStreamReader<B>,
        injection: Box<dyn Linear<B>>,
    },
}

pub struct GatedResidualConnection<B: Backend> {
    model_dim: u32,
    stream_count: u32,
    read: GatedConnectionRead<B>,
    update: <B::Kernels as Kernels>::GatedResidualUpdateKernel,
}

impl<B: Backend> GatedResidualConnection<B> {
    pub(super) async fn new(
        model_dim: u32,
        data_type: DataType,
        config: &GatedResidualConfig,
        input_rht: Option<InputRhtParameters<B>>,
        parameter_tree: &ParameterTree<'_, B>,
        context: &B::Context,
    ) -> Result<Self, ResidualNewError<B>> {
        if data_type != DataType::BF16 {
            return Err(ResidualNewError::UnsupportedDataType {
                residual: "Gated residual",
                data_type,
            });
        }
        let reader_tree = parameter_tree.subtree("reader");
        let injection_tree = parameter_tree.subtree("injection");
        let read = if let Some(fused) =
            FusedGatedRead::try_new(model_dim, config, input_rht.as_ref(), &reader_tree, Some(&injection_tree), context)
                .await?
        {
            GatedConnectionRead::Fused(fused)
        } else {
            let reader = GatedStreamReader::new(model_dim, data_type, config, input_rht, &reader_tree, context).await?;
            let injection = <dyn Linear<B>>::new(
                config.stream_count * model_dim,
                config.stream_count,
                data_type,
                false,
                &injection_tree,
                context,
            )
            .await?;
            GatedConnectionRead::Unfused {
                reader,
                injection,
            }
        };
        let update = <B::Kernels as Kernels>::GatedResidualUpdateKernel::new(context, data_type)
            .map_err(ResidualNewError::Backend)?;

        Ok(Self {
            model_dim,
            stream_count: config.stream_count,
            read,
            update,
        })
    }

    pub(super) fn encode<E: From<ResidualEncodeError<B>>>(
        &self,
        stream: B::ScratchBuffer,
        row_count: u32,
        pre_norm: Option<&Normalization<B>>,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
        sublayer_body: impl FnOnce(
            SublayerInput<B>,
            &mut <B::CommandBuffer as CommandBuffer>::Encoding,
        ) -> Result<B::ScratchBuffer, E>,
    ) -> Result<B::ScratchBuffer, E> {
        let (mixed, injection_logits) = match &self.read {
            GatedConnectionRead::Fused(fused) => {
                let (mixed, injection) = fused.encode(&stream, 0, row_count, command_buffer)?;
                (mixed, injection.expect("GatedResidualConnection requires injection logits"))
            },
            GatedConnectionRead::Unfused {
                reader,
                injection,
            } => {
                let (normalized, mixed) = reader.encode(&stream, 0, row_count, command_buffer)?;
                let injection_logits = injection
                    .encode(normalized, row_count, command_buffer)
                    .map_err(ResidualEncodeError::LinearEncode)?;
                (mixed, injection_logits)
            },
        };

        let input = encode_pre_norm(pre_norm, MaybeOwned::Owned(mixed), row_count, command_buffer)?;
        let update = sublayer_body(SublayerInput::Single(input), command_buffer)?;

        let mut output = command_buffer.allocate_scratch(stream.size()).map_err(ResidualEncodeError::Backend)?;
        self.update.encode(
            &stream,
            &injection_logits,
            &update,
            &mut output,
            self.model_dim,
            self.stream_count,
            row_count * self.stream_count * self.model_dim,
            command_buffer,
        );
        Ok(output)
    }
}

enum GatedHeadRead<B: Backend> {
    Fused(FusedGatedRead<B>),
    Unfused(GatedStreamReader<B>),
}

pub struct GatedResidualHead<B: Backend> {
    model_dim: u32,
    stream_count: u32,
    reader: GatedHeadRead<B>,
    expand: <B::Kernels as Kernels>::GatedResidualExpandKernel,
    mean_pool: <B::Kernels as Kernels>::PoolingMeanKernel,
}

impl<B: Backend> GatedResidualHead<B> {
    pub(super) async fn new(
        model_dim: u32,
        data_type: DataType,
        config: &GatedResidualConfig,
        parameter_tree: &ParameterTree<'_, B>,
        context: &B::Context,
    ) -> Result<Self, ResidualNewError<B>> {
        if data_type != DataType::BF16 {
            return Err(ResidualNewError::UnsupportedDataType {
                residual: "Gated residual",
                data_type,
            });
        }
        let reader_tree = parameter_tree.subtree("reader");
        let reader =
            if let Some(fused) = FusedGatedRead::try_new(model_dim, config, None, &reader_tree, None, context).await? {
                GatedHeadRead::Fused(fused)
            } else {
                GatedHeadRead::Unfused(
                    GatedStreamReader::new(model_dim, data_type, config, None, &reader_tree, context).await?,
                )
            };
        Ok(Self {
            model_dim,
            stream_count: config.stream_count,
            reader,
            expand: <B::Kernels as Kernels>::GatedResidualExpandKernel::new(context, data_type)
                .map_err(ResidualNewError::Backend)?,
            mean_pool: <B::Kernels as Kernels>::PoolingMeanKernel::new(context, data_type)
                .map_err(ResidualNewError::Backend)?,
        })
    }

    pub(super) fn expand(
        &self,
        embeddings: B::ScratchBuffer,
        row_count: u32,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<ResidualStream<B>, B::Error> {
        let mut stream = command_buffer.allocate_scratch(embeddings.size() * self.stream_count as usize)?;
        self.expand.encode(
            &embeddings,
            &mut stream,
            self.model_dim,
            self.stream_count,
            row_count * self.stream_count * self.model_dim,
            command_buffer,
        );
        Ok(ResidualStream::Single(stream))
    }

    /// Averages the parallel residual paths for each token.
    pub(super) fn average_residuals(
        &self,
        residuals: &B::ScratchBuffer,
        row_count: u32,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<B::ScratchBuffer, B::Error> {
        let mut features = command_buffer.allocate_scratch(residuals.size() / self.stream_count as usize)?;
        self.mean_pool.encode(residuals, &mut features, self.stream_count, self.model_dim, row_count, command_buffer);
        Ok(features)
    }

    pub(super) fn readout(
        &self,
        stream: &ResidualStream<B>,
        row_offset: u32,
        row_count: u32,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<B::ScratchBuffer, ResidualEncodeError<B>> {
        let stream = stream.as_single().unwrap();
        match &self.reader {
            GatedHeadRead::Fused(fused) => {
                let (mixed, _) = fused.encode(stream, row_offset, row_count, command_buffer)?;
                Ok(mixed)
            },
            GatedHeadRead::Unfused(reader) => {
                let (_, mixed) = reader.encode(stream, row_offset, row_count, command_buffer)?;
                Ok(mixed)
            },
        }
    }
}
