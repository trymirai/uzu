use std::sync::Arc;

use super::{PendingUpdate, ResidualEncodeError, ResidualNewError, ResidualStream, SublayerInput, encode_pre_norm};
use crate::{
    backends::common::{
        Backend, Buffer, CommandBuffer, CommandBufferEncoding, Kernels,
        gpu_types::activation_transform::ActivationTransformOp,
        kernel::{
            ActivationFormat, ActivationQuantization, GatedResidualExpandKernel, GatedResidualLowRankActivationKernel,
            GatedResidualMixKernel, GatedResidualUpdateKernel, PoolingMeanKernel,
            activation_transform::ACTIVATION_SCALE_GROUP_SIZE,
            matmul::{MatmulA, MatmulKernel},
        },
    },
    config::residual::gated::GatedResidualConfig,
    data_type::DataType,
    encodable_block::{
        linear::{
            InputAccess, InputPreparationMode, InputRhtParameters, Linear, LinearBlockError, LinearInputPreparation,
            OutputBasis, OutputRows, OutputStack, ScalarPreparation,
        },
        normalization::{Normalization, ShortcutMode},
    },
    safetensors::ParameterTree,
    utils::maybe_owned::MaybeOwned,
};

struct GatedStreamReader<B: Backend> {
    model_dim: u32,
    stream_count: u32,
    low_rank_dim: u32,
    norm: Normalization<B>,
    down_projection: OutputStack<B>,
    /// Prepares the down projection's input when the norm did not (`None`: the projection prepares it itself).
    down_input: Option<ScalarPreparation<B>>,
    up_projection: Box<dyn Linear<B>>,
    low_rank_activation: <B::Kernels as Kernels>::GatedResidualLowRankActivationKernel,
    fused_activation: Option<FusedActivation<B>>,
    mix: <B::Kernels as Kernels>::GatedResidualMixKernel,
    rht_signs: Option<Arc<B::GlobalGpuBuffer>>,
}

/// The low-rank activation writing the up projection's prepared input: rotated by `rht_signs`, quantized when the
/// batch's format is `quantized`'s. Each pair is indexed by whether it sums the down projection's split-K partials.
struct FusedActivation<B: Backend> {
    rht_signs: Arc<B::GlobalGpuBuffer>,
    rotated: [<B::Kernels as Kernels>::GatedResidualLowRankActivationKernel; 2],
    quantized: Option<(ActivationQuantization, [<B::Kernels as Kernels>::GatedResidualLowRankActivationKernel; 2])>,
}

impl<B: Backend> GatedStreamReader<B> {
    async fn new(
        model_dim: u32,
        data_type: DataType,
        config: &GatedResidualConfig,
        input_rht: Option<InputRhtParameters<B>>,
        injection_weights: Option<B::GlobalGpuBuffer>,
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
        let down_tree = parameter_tree.subtree("down_projection").subtree("weights");
        let fused_input = <B::Kernels as Kernels>::MatmulKernel::prefers_fused_input_preparation(context);
        let (down_projection, down_preparation) = OutputStack::load(
            stream_dim,
            config.low_rank_dim,
            data_type,
            data_type,
            data_type,
            down_tree.metadata("spec").map_err(LinearBlockError::from)?,
            &down_tree,
            None,
            if fused_input {
                InputPreparationMode::AllowExternal {
                    allow_quantized_activations: true,
                }
            } else {
                InputPreparationMode::InLinear
            },
            InputAccess::Preserve,
            OutputBasis::Original,
            context,
        )
        .await?;
        let (down_input, prepared_input) = match down_preparation {
            Some(LinearInputPreparation {
                rht,
                activation_format,
            }) => (
                Some(
                    ScalarPreparation::new(stream_dim, data_type, Some(&rht), activation_format, false, context)
                        .map_err(ResidualNewError::Backend)?,
                ),
                match activation_format {
                    ActivationFormat::Int8(quantization) => Some((rht, quantization)),
                    _ => None,
                },
            ),
            None => (None, None),
        };
        let norm = Normalization::new_mixture(
            Some(config.stream_count),
            injection_weights,
            prepared_input,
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
        let up_tree = parameter_tree.subtree("up_projection");
        let (up_projection, up_preparation) = if fused_input {
            <dyn Linear<B>>::new_for_fused_input(config.low_rank_dim, stream_dim, data_type, false, &up_tree, context)
                .await?
        } else {
            (<dyn Linear<B>>::new(config.low_rank_dim, stream_dim, data_type, false, &up_tree, context).await?, None)
        };
        let low_rank_activation = |ops, hadamard_size, grouped_by_weight_nibble, sum_group_size, sums_partials| {
            <B::Kernels as Kernels>::GatedResidualLowRankActivationKernel::new(
                context,
                data_type,
                ops,
                hadamard_size,
                grouped_by_weight_nibble,
                sum_group_size,
                sums_partials,
            )
            .map_err(ResidualNewError::Backend)
        };
        let fused_activation = up_preparation
            .map(
                |LinearInputPreparation {
                     rht,
                     activation_format,
                 }| {
                    assert!(
                        config.low_rank_dim.is_multiple_of(ACTIVATION_SCALE_GROUP_SIZE),
                        "rotates whole simdgroups"
                    );
                    let pair = |ops, grouped_by_weight_nibble, sum_group_size| {
                        let new = |sums_partials| {
                            low_rank_activation(
                                ops,
                                rht.hadamard_size,
                                grouped_by_weight_nibble,
                                sum_group_size,
                                sums_partials,
                            )
                        };
                        Ok::<_, ResidualNewError<B>>([new(false)?, new(true)?])
                    };
                    let quantized = match activation_format {
                        ActivationFormat::Int8(quantization) => Some((
                            quantization,
                            pair(
                                if quantization.sum_group_size().is_some() {
                                    ActivationTransformOp::QuantizeWithGroupSums
                                } else {
                                    ActivationTransformOp::Quantize
                                },
                                quantization.code_layout().is_grouped_by_nibble(),
                                quantization.sum_group_size().unwrap_or(quantization.scale_group_size()),
                            )?,
                        )),
                        _ => None,
                    };
                    Ok::<_, ResidualNewError<B>>(FusedActivation {
                        rotated: pair(ActivationTransformOp::InputRht, false, 0)?,
                        quantized,
                        rht_signs: rht.signs,
                    })
                },
            )
            .transpose()?;

        let (hadamard_size, rht_signs) = input_rht.map(|rht| (rht.hadamard_size, rht.signs)).unzip();
        Ok(Self {
            model_dim,
            stream_count: config.stream_count,
            low_rank_dim: config.low_rank_dim,
            norm,
            down_projection,
            down_input,
            up_projection,
            low_rank_activation: low_rank_activation(ActivationTransformOp::InputRht, 0, false, 0, false)?,
            fused_activation,
            mix: <B::Kernels as Kernels>::GatedResidualMixKernel::new(context, data_type, hadamard_size.unwrap_or(0))
                .map_err(ResidualNewError::Backend)?,
            rht_signs,
        })
    }

    /// Adds `pending` into `stream`, returns the normalized streams (`[row_count, stream_count, model_dim]`), their
    /// mix (`[row_count, model_dim]`) and, from a norm with injection weights, the partial injection dots: always after
    /// a pending update gated by dots, otherwise up to `INJECTION_DOT_MAX_ROWS` rows.
    fn encode(
        &self,
        stream: &mut B::ScratchBuffer,
        pending: Option<PendingUpdate<B>>,
        row_offset: u32,
        row_count: u32,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<(B::ScratchBuffer, B::ScratchBuffer, Option<B::ScratchBuffer>), ResidualEncodeError<B>> {
        let injection_dots = self.norm.has_injection_dots()
            && pending.as_ref().map_or(row_count <= INJECTION_DOT_MAX_ROWS, |pending| pending.from_dots);
        let (normalized, dots, prepared) = match pending {
            _ if injection_dots => {
                debug_assert_eq!(row_offset, 0);
                let (normalized, dots, prepared) = self
                    .norm
                    .encode_injection_dots(
                        stream,
                        pending.as_ref().map(|pending| (&pending.update, &pending.injection_logits)),
                        row_count * self.stream_count,
                        command_buffer,
                    )
                    .map_err(ResidualEncodeError::Backend)?;
                (normalized, Some(dots), prepared)
            },
            Some(pending) => (
                self.norm
                    .encode_gated_add(
                        &pending.update,
                        &pending.injection_logits,
                        pending.from_dots,
                        stream,
                        row_offset * self.stream_count,
                        row_count * self.stream_count,
                        command_buffer,
                    )
                    .map_err(ResidualEncodeError::Backend)?,
                None,
                None,
            ),
            None => (
                self.norm
                    .encode(
                        &*stream,
                        row_offset * self.stream_count,
                        row_count * self.stream_count,
                        None::<&mut B::ScratchBuffer>,
                        command_buffer,
                    )
                    .map_err(ResidualEncodeError::Backend)?,
                None,
                None,
            ),
        };

        // The norm's int8 output when it matches this batch's format, else prepared here or by the projection.
        let down_format = self.down_projection.select_activation_format(row_count, None, command_buffer.context());
        let prepared = match (prepared, &self.down_input) {
            (Some(prepared), _)
                if matches!(&prepared, MatmulA::Int8Symmetric { quantization, .. }
                    if down_format == ActivationFormat::Int8(*quantization)) =>
            {
                Some(prepared)
            },
            (_, Some(preparation)) => preparation
                .prepare(&normalized, row_count, down_format, command_buffer)
                .map_err(ResidualEncodeError::Backend)?,
            (_, None) => None,
        };
        let down_input = prepared.as_ref().map_or(MatmulA::full_precision(&normalized), MatmulA::as_ref);
        let up_input = match &self.fused_activation {
            None => {
                let mut low_rank = self.down_projection.encode_input(
                    down_input,
                    row_count,
                    OutputRows::<&B::ScratchBuffer>::Prefix(self.low_rank_dim),
                    command_buffer,
                )?;
                self.low_rank_activation.encode(
                    &mut low_rank,
                    None::<&B::ScratchBuffer>,
                    None,
                    None::<&mut B::ScratchBuffer>,
                    None::<&mut B::ScratchBuffer>,
                    None::<&mut B::ScratchBuffer>,
                    None::<&B::GlobalGpuBuffer>,
                    self.stream_count,
                    self.low_rank_dim,
                    row_count * self.low_rank_dim,
                    command_buffer,
                );
                MatmulA::full_precision(low_rank)
            },
            Some(fused) => {
                let (mut low_rank, partials) =
                    self.down_projection.encode_unreduced(down_input, row_count, command_buffer)?;
                let (partial_sums, partition_count) = partials.unzip();
                let format = self.up_projection.select_activation_format(row_count, None, command_buffer.context());
                let quantized = fused
                    .quantized
                    .as_ref()
                    .filter(|(quantization, _)| format == ActivationFormat::Int8(*quantization));
                let mut prepared = quantized
                    .map(|(quantization, _)| quantization.allocate::<B>(row_count, self.low_rank_dim, command_buffer))
                    .transpose()
                    .map_err(ResidualEncodeError::Backend)?;
                let (codes, scales, group_sums) = match &mut prepared {
                    Some(MatmulA::Int8Symmetric {
                        values,
                        scales,
                        group_sums,
                        ..
                    }) => (Some(values), Some(scales), group_sums.as_mut()),
                    _ => (None, None, None),
                };
                let kernels = quantized.map_or(&fused.rotated, |(_, kernels)| kernels);
                kernels[usize::from(partial_sums.is_some())].encode(
                    &mut low_rank,
                    partial_sums.as_ref(),
                    partition_count,
                    codes,
                    scales,
                    group_sums,
                    Some(&*fused.rht_signs),
                    self.stream_count,
                    self.low_rank_dim,
                    row_count * self.low_rank_dim,
                    command_buffer,
                );
                prepared.unwrap_or_else(|| MatmulA::full_precision(low_rank))
            },
        };
        let mix_logits = self.up_projection.encode_input(up_input, row_count, command_buffer)?;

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

        Ok((normalized, mixed, dots))
    }
}

/// Up to this many rows the reader norm computes the injection logits' partial dots, so the injection projection does
/// not run; above it (prefill) re-reading the injection weights per row costs more than the projection.
const INJECTION_DOT_MAX_ROWS: u32 = 8;

pub struct GatedResidualConnection<B: Backend> {
    reader: GatedStreamReader<B>,
    injection: Box<dyn Linear<B>>,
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
        let injection_weights = parameter_tree
            .subtree("injection")
            .subtree("weights")
            .read_buffer("weights", &[config.stream_count, config.stream_count * model_dim], data_type)
            .await
            .map_err(LinearBlockError::from)?;
        let reader = GatedStreamReader::new(
            model_dim,
            data_type,
            config,
            input_rht,
            Some(injection_weights),
            &parameter_tree.subtree("reader"),
            context,
        )
        .await?;
        let injection = <dyn Linear<B>>::new(
            config.stream_count * model_dim,
            config.stream_count,
            data_type,
            false,
            &parameter_tree.subtree("injection"),
            context,
        )
        .await?;
        let update = <B::Kernels as Kernels>::GatedResidualUpdateKernel::new(context, data_type)
            .map_err(ResidualNewError::Backend)?;

        Ok(Self {
            reader,
            injection,
            update,
        })
    }

    pub(super) fn encode<E: From<ResidualEncodeError<B>>>(
        &self,
        mut stream: B::ScratchBuffer,
        pending: &mut Option<PendingUpdate<B>>,
        row_count: u32,
        pre_norm: Option<&Normalization<B>>,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
        sublayer_body: impl FnOnce(
            SublayerInput<B>,
            &mut <B::CommandBuffer as CommandBuffer>::Encoding,
        ) -> Result<B::ScratchBuffer, E>,
    ) -> Result<B::ScratchBuffer, E> {
        let (normalized, mixed, dots) =
            self.reader.encode(&mut stream, pending.take(), 0, row_count, command_buffer)?;
        let from_dots = dots.is_some();
        let injection_logits = match dots {
            Some(dots) => dots,
            None => self
                .injection
                .encode(normalized, row_count, command_buffer)
                .map_err(ResidualEncodeError::LinearEncode)?,
        };

        let input = encode_pre_norm(pre_norm, MaybeOwned::Owned(mixed), row_count, command_buffer)?;
        let update = sublayer_body(SublayerInput::Single(input), command_buffer)?;

        *pending = Some(PendingUpdate {
            update,
            injection_logits,
            from_dots,
        });
        Ok(stream)
    }

    pub(super) fn materialize(
        &self,
        mut stream: B::ScratchBuffer,
        pending: PendingUpdate<B>,
        row_count: u32,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<B::ScratchBuffer, B::Error> {
        if pending.from_dots {
            // The reader norm adds a dots-gated update in place; its normalized output is not needed.
            self.reader.norm.encode_gated_add(
                &pending.update,
                &pending.injection_logits,
                true,
                &mut stream,
                0,
                row_count * self.reader.stream_count,
                command_buffer,
            )?;
            return Ok(stream);
        }
        let mut output = command_buffer.allocate_scratch(stream.size())?;
        let model_dim = self.reader.model_dim;
        let stream_count = self.reader.stream_count;
        self.update.encode(
            &stream,
            &pending.injection_logits,
            &pending.update,
            &mut output,
            model_dim,
            stream_count,
            row_count * stream_count * model_dim,
            command_buffer,
        );
        Ok(output)
    }
}

pub struct GatedResidualHead<B: Backend> {
    reader: GatedStreamReader<B>,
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
        Ok(Self {
            reader: GatedStreamReader::new(
                model_dim,
                data_type,
                config,
                None,
                None,
                &parameter_tree.subtree("reader"),
                context,
            )
            .await?,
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
        let model_dim = self.reader.model_dim;
        let stream_count = self.reader.stream_count;
        let mut stream = command_buffer.allocate_scratch(embeddings.size() * stream_count as usize)?;
        self.expand.encode(
            &embeddings,
            &mut stream,
            model_dim,
            stream_count,
            row_count * stream_count * model_dim,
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
        let stream_count = self.reader.stream_count;
        let mut features = command_buffer.allocate_scratch(residuals.size() / stream_count as usize)?;
        self.mean_pool.encode(residuals, &mut features, stream_count, self.reader.model_dim, row_count, command_buffer);
        Ok(features)
    }

    pub(super) fn readout(
        &self,
        stream: &mut ResidualStream<B>,
        pending: Option<PendingUpdate<B>>,
        row_offset: u32,
        row_count: u32,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<B::ScratchBuffer, ResidualEncodeError<B>> {
        let ResidualStream::Single(stream) = stream else {
            unreachable!()
        };
        let (_, mixed, _) = self.reader.encode(stream, pending, row_offset, row_count, command_buffer)?;
        Ok(mixed)
    }
}
