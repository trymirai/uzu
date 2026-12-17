use std::sync::Arc;

use super::{ResidualEncodeError, ResidualNewError, ResidualStream, SublayerInput, encode_pre_norm};
use crate::{
    backends::common::{
        Backend, Buffer, BufferRef, CommandBufferEncoding, Encoder, Kernels,
        kernel::{
            GatedResidualExpandKernel, GatedResidualLowRankActivationKernel, GatedResidualMixKernel,
            GatedResidualUpdateKernel, PoolingMeanKernel, matmul::MatmulA,
        },
    },
    config::residual::gated::GatedResidualConfig,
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

struct GatedStreamReader<B: Backend> {
    model_dim: u32,
    stream_count: u32,
    low_rank_dim: u32,
    norm: Normalization<B>,
    down_projection: OutputStack<B>,
    up_projection: Box<dyn Linear<B>>,
    low_rank_activation: <B::Kernels as Kernels<B>>::GatedResidualLowRankActivationKernel,
    mix: <B::Kernels as Kernels<B>>::GatedResidualMixKernel,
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
            low_rank_activation: <B::Kernels as Kernels<B>>::GatedResidualLowRankActivationKernel::new(
                context, data_type,
            )
            .map_err(ResidualNewError::Backend)?,
            mix: <B::Kernels as Kernels<B>>::GatedResidualMixKernel::new(
                context,
                data_type,
                hadamard_size.unwrap_or(0),
            )
            .map_err(ResidualNewError::Backend)?,
            rht_signs,
        })
    }

    /// Returns the normalized streams (`[row_count, stream_count, model_dim]`) and their low-rank down projection.
    fn encode_down(
        &self,
        stream: impl BufferRef<B>,
        row_offset: u32,
        row_count: u32,
        command_buffer: &mut Encoder<B>,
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

        let low_rank = self.down_projection.encode_input(
            MatmulA::full_precision(&normalized),
            row_count,
            OutputRows::<&B::ScratchBuffer>::Prefix(self.low_rank_dim),
            command_buffer,
        )?;
        Ok((normalized, low_rank))
    }

    /// Returns the mix of the normalized streams (`[row_count, model_dim]`).
    fn encode_mix(
        &self,
        normalized: B::ScratchBuffer,
        mut low_rank: B::ScratchBuffer,
        row_count: u32,
        command_buffer: &mut Encoder<B>,
    ) -> Result<B::ScratchBuffer, ResidualEncodeError<B>> {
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

        Ok(mixed)
    }
}

pub struct GatedResidualConnection<B: Backend> {
    reader: GatedStreamReader<B>,
    injection: OutputStack<B>,
    update: <B::Kernels as Kernels<B>>::GatedResidualUpdateKernel,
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
        let reader =
            GatedStreamReader::new(model_dim, data_type, config, input_rht, &parameter_tree.subtree("reader"), context)
                .await?;
        let injection_tree = parameter_tree.subtree("injection").subtree("weights");
        let (injection, _) = OutputStack::load(
            config.stream_count * model_dim,
            config.stream_count,
            data_type,
            data_type,
            data_type,
            injection_tree.metadata("spec").map_err(LinearBlockError::from)?,
            &injection_tree,
            None,
            InputPreparationMode::InLinear,
            InputAccess::Preserve,
            OutputBasis::Original,
            context,
        )
        .await?;
        let update = <B::Kernels as Kernels<B>>::GatedResidualUpdateKernel::new(context, data_type)
            .map_err(ResidualNewError::Backend)?;

        Ok(Self {
            reader,
            injection,
            update,
        })
    }

    pub(super) fn encode<E: From<ResidualEncodeError<B>>>(
        &self,
        stream: B::ScratchBuffer,
        row_count: u32,
        output_rows: u32,
        pre_norm: Option<&Normalization<B>>,
        command_buffer: &mut Encoder<B>,
        sublayer_body: impl FnOnce(SublayerInput<B>, &mut Encoder<B>) -> Result<Option<B::ScratchBuffer>, E>,
    ) -> Result<B::ScratchBuffer, E> {
        let (normalized, low_rank) = self.reader.encode_down(&stream, 0, row_count, command_buffer)?;
        let skipped = (row_count - output_rows) as usize;
        let injection_logits = if output_rows == 0 {
            None
        } else {
            let offset = normalized.size() / row_count as usize * skipped;
            let logits = self
                .injection
                .encode_input(
                    MatmulA::full_precision(normalized.subrange(offset..)),
                    output_rows,
                    OutputRows::<&B::ScratchBuffer>::Prefix(self.reader.stream_count),
                    command_buffer,
                )
                .map_err(ResidualEncodeError::LinearEncode)?;
            Some(logits)
        };
        let mixed = self.reader.encode_mix(normalized, low_rank, row_count, command_buffer)?;

        let input = encode_pre_norm(pre_norm, MaybeOwned::Owned(mixed), row_count, command_buffer)?;
        let update = sublayer_body(SublayerInput::Single(input), command_buffer)?;
        let Some((injection_logits, update)) = injection_logits.zip(update) else {
            debug_assert_eq!(output_rows, 0);
            return Ok(stream);
        };

        let suffix = stream.subrange(stream.size() / row_count as usize * skipped..);
        let mut output = command_buffer.allocate_scratch(suffix.size()).map_err(ResidualEncodeError::Backend)?;
        let model_dim = self.reader.model_dim;
        let stream_count = self.reader.stream_count;
        self.update.encode(
            suffix,
            &injection_logits,
            &update,
            &mut output,
            model_dim,
            stream_count,
            output_rows * stream_count * model_dim,
            command_buffer,
        );
        Ok(output)
    }
}

pub struct GatedResidualHead<B: Backend> {
    reader: GatedStreamReader<B>,
    expand: <B::Kernels as Kernels<B>>::GatedResidualExpandKernel,
    mean_pool: <B::Kernels as Kernels<B>>::PoolingMeanKernel,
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
                &parameter_tree.subtree("reader"),
                context,
            )
            .await?,
            expand: <B::Kernels as Kernels<B>>::GatedResidualExpandKernel::new(context, data_type)
                .map_err(ResidualNewError::Backend)?,
            mean_pool: <B::Kernels as Kernels<B>>::PoolingMeanKernel::new(context, data_type)
                .map_err(ResidualNewError::Backend)?,
        })
    }

    pub(super) fn expand(
        &self,
        embeddings: B::ScratchBuffer,
        row_count: u32,
        command_buffer: &mut Encoder<B>,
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
        residuals: impl BufferRef<B>,
        row_count: u32,
        command_buffer: &mut Encoder<B>,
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
        command_buffer: &mut Encoder<B>,
    ) -> Result<B::ScratchBuffer, ResidualEncodeError<B>> {
        let stream = stream.as_single().unwrap();
        let (normalized, low_rank) = self.reader.encode_down(stream, row_offset, row_count, command_buffer)?;
        self.reader.encode_mix(normalized, low_rank, row_count, command_buffer)
    }
}
