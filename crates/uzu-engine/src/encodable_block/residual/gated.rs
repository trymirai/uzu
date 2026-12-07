use super::{PendingUpdate, ResidualEncodeError, ResidualNewError, ResidualStream, SublayerInput, encode_pre_norm};
use crate::{
    backends::common::{
        Backend, Buffer, BufferRef, CommandBuffer, CommandBufferEncoding, Kernels,
        kernel::{
            GatedResidualExpandKernel, GatedResidualLowRankActivationKernel, GatedResidualMixKernel,
            GatedResidualUpdateKernel, PoolingMeanKernel, matmul::MatmulA,
        },
    },
    config::residual::gated::GatedResidualConfig,
    data_type::DataType,
    encodable_block::{
        linear::{
            InputAccess, InputPreparationMode, InputRhtParameters, Linear, LinearBlockError, MhcReaderUpMixOutput,
            OutputBasis, OutputRows, OutputStack,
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
    up_projection: OutputStack<B>,
    low_rank_activation: <B::Kernels as Kernels>::GatedResidualLowRankActivationKernel,
    mix: <B::Kernels as Kernels>::GatedResidualMixKernel,
    mix_rht: Option<InputRhtParameters<B>>,
}

impl<B: Backend> GatedStreamReader<B> {
    async fn new(
        model_dim: u32,
        data_type: DataType,
        config: &GatedResidualConfig,
        input_rht: Option<InputRhtParameters<B>>,
        allow_gated_add: bool,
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
        let mut norm = Normalization::new_mixture(
            Some(config.stream_count),
            allow_gated_add,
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
        if down_projection.supports_gated_reader_prepare() {
            norm.enable_gated_reader_prepare(context).map_err(ResidualNewError::Backend)?;
        }
        let (up_projection, _) = OutputStack::load_from_tree(
            config.low_rank_dim,
            stream_dim,
            data_type,
            data_type,
            data_type,
            false,
            InputPreparationMode::InLinear,
            InputAccess::MayOverwrite,
            OutputBasis::Original,
            &parameter_tree.subtree("up_projection"),
            context,
        )
        .await?;

        let hadamard_size = input_rht.as_ref().map_or(0, |rht| rht.hadamard_size);
        Ok(Self {
            model_dim,
            stream_count: config.stream_count,
            low_rank_dim: config.low_rank_dim,
            norm,
            down_projection,
            up_projection,
            low_rank_activation: <B::Kernels as Kernels>::GatedResidualLowRankActivationKernel::new(context, data_type)
                .map_err(ResidualNewError::Backend)?,
            mix: <B::Kernels as Kernels>::GatedResidualMixKernel::new(context, data_type, hadamard_size)
                .map_err(ResidualNewError::Backend)?,
            mix_rht: input_rht,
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

        self.encode_normalized(normalized, row_count, false, command_buffer)
    }

    fn encode_pending(
        &self,
        stream: &mut B::ScratchBuffer,
        pending: &PendingUpdate<B>,
        row_count: u32,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<(B::ScratchBuffer, B::ScratchBuffer), ResidualEncodeError<B>> {
        let normalized_and_low_rank = self.down_projection.try_encode_gated_reader_prepare(
            row_count,
            command_buffer,
            |signs, command_buffer| {
                self.norm.encode_gated_add_prepare(
                    &pending.update,
                    &pending.injection_logits,
                    stream,
                    signs,
                    row_count * self.stream_count,
                    command_buffer,
                )
            },
        )?;
        let Some((normalized, low_rank)) = normalized_and_low_rank else {
            let normalized = self
                .norm
                .encode_gated_add(
                    &pending.update,
                    &pending.injection_logits,
                    stream,
                    row_count * self.stream_count,
                    command_buffer,
                )
                .map_err(ResidualEncodeError::Backend)?;

            // Pending updates are created only by the prefill-only defer path.
            return self.encode_normalized(normalized, row_count, true, command_buffer);
        };

        self.encode_normalized_and_projected(normalized, low_rank, row_count, true, command_buffer)
    }

    fn encode_normalized(
        &self,
        normalized: B::ScratchBuffer,
        row_count: u32,
        allow_mhc_up_mix: bool,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<(B::ScratchBuffer, B::ScratchBuffer), ResidualEncodeError<B>> {
        let low_rank = self.down_projection.encode_input(
            MatmulA::full_precision(&normalized),
            row_count,
            OutputRows::<&B::ScratchBuffer>::Prefix(self.low_rank_dim),
            command_buffer,
        )?;

        self.encode_normalized_and_projected(normalized, low_rank, row_count, allow_mhc_up_mix, command_buffer)
    }

    fn encode_normalized_and_projected(
        &self,
        normalized: B::ScratchBuffer,
        mut low_rank: B::ScratchBuffer,
        row_count: u32,
        allow_mhc_up_mix: bool,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<(B::ScratchBuffer, B::ScratchBuffer), ResidualEncodeError<B>> {
        self.low_rank_activation.encode(
            &mut low_rank,
            self.stream_count,
            row_count * self.low_rank_dim,
            command_buffer,
        );
        let optimized = if allow_mhc_up_mix {
            self.up_projection.encode_mhc_reader_up_mix(
                &low_rank,
                &normalized,
                self.mix_rht.as_ref(),
                row_count,
                self.model_dim,
                self.stream_count,
                command_buffer,
            )?
        } else {
            None
        };
        let mix_logits = match optimized {
            Some(MhcReaderUpMixOutput::Fused(mixed)) => return Ok((normalized, mixed)),
            Some(MhcReaderUpMixOutput::Projected(logits)) => logits,
            None => self.up_projection.encode(low_rank, row_count, command_buffer)?,
        };

        let mut mixed = command_buffer
            .allocate_scratch(normalized.size() / self.stream_count as usize)
            .map_err(ResidualEncodeError::Backend)?;
        self.mix.encode(
            &normalized,
            &mix_logits,
            self.mix_rht.as_ref().map(|rht| &*rht.signs),
            &mut mixed,
            self.model_dim,
            self.stream_count,
            row_count * self.model_dim,
            command_buffer,
        );

        Ok((normalized, mixed))
    }
}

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
        allow_gated_add: bool,
        parameter_tree: &ParameterTree<'_, B>,
        context: &B::Context,
    ) -> Result<Self, ResidualNewError<B>> {
        let reader = GatedStreamReader::new(
            model_dim,
            data_type,
            config,
            input_rht,
            allow_gated_add,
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
        defer_update: bool,
        row_count: u32,
        pre_norm: Option<&Normalization<B>>,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
        sublayer_body: impl FnOnce(
            SublayerInput<B>,
            &mut <B::CommandBuffer as CommandBuffer>::Encoding,
        ) -> Result<B::ScratchBuffer, E>,
    ) -> Result<B::ScratchBuffer, E> {
        let (normalized, mixed) = self.encode_reader(&mut stream, pending, row_count, command_buffer)?;

        let injection_logits =
            self.injection.encode(normalized, row_count, command_buffer).map_err(ResidualEncodeError::LinearEncode)?;

        let input = encode_pre_norm(pre_norm, MaybeOwned::Owned(mixed), row_count, command_buffer)?;
        let update = sublayer_body(SublayerInput::Single(input), command_buffer)?;

        if defer_update {
            *pending = Some(PendingUpdate {
                update,
                injection_logits,
            });
            return Ok(stream);
        }

        let mut output = command_buffer.allocate_scratch(stream.size()).map_err(ResidualEncodeError::Backend)?;
        let model_dim = self.reader.model_dim;
        let stream_count = self.reader.stream_count;
        self.update.encode(
            &stream,
            &injection_logits,
            &update,
            &mut output,
            model_dim,
            stream_count,
            row_count * stream_count * model_dim,
            command_buffer,
        );
        Ok(output)
    }

    fn encode_reader(
        &self,
        stream: &mut B::ScratchBuffer,
        pending: &mut Option<PendingUpdate<B>>,
        row_count: u32,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<(B::ScratchBuffer, B::ScratchBuffer), ResidualEncodeError<B>> {
        match pending.take() {
            Some(pending) => self.reader.encode_pending(stream, &pending, row_count, command_buffer),
            None => self.reader.encode(&*stream, 0, row_count, command_buffer),
        }
    }

    pub(in crate::encodable_block) fn encode_read_input(
        &self,
        stream: &mut B::ScratchBuffer,
        pending: &mut Option<PendingUpdate<B>>,
        row_count: u32,
        pre_norm: Option<&Normalization<B>>,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<B::ScratchBuffer, ResidualEncodeError<B>> {
        let mixed = self.encode_reader(stream, pending, row_count, command_buffer)?.1;
        encode_pre_norm(pre_norm, MaybeOwned::Owned(mixed), row_count, command_buffer)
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
                false,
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
        stream: &ResidualStream<B>,
        row_offset: u32,
        row_count: u32,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<B::ScratchBuffer, ResidualEncodeError<B>> {
        let stream = stream.as_single().unwrap();
        let (_, mixed) = self.reader.encode(stream, row_offset, row_count, command_buffer)?;
        Ok(mixed)
    }
}
