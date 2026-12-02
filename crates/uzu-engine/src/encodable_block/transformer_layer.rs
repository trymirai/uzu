use std::sync::Arc;

use derive_more::Debug;
use thiserror::Error;

use crate::{
    backends::common::{
        Backend, BufferRef, CommandBufferEncoding,
        kernel::{ActivationTransform, matmul::MatmulA},
    },
    config::{
        residual::{AnyConnectionConfig, AnyResidualConfig, block_attention::QKVReadMode},
        token_mixer::AnyTokenMixerConfig,
        transformer_layer::{SublayerConfigCommon, TransformerLayerConfig, TransformerLayerConvConfig},
    },
    data_type::DataType,
    encodable_block::{
        batch_topology::BatchTopology,
        convolution::{CausalConvState, ConvolutionNewError, SeparableCausalConv, StatefulCausalConv},
        embedding_table_disk::SharedFiles,
        linear::{
            InputAccess, InputPreparationMode, InputRhtParameters, LinearBlockError, LinearEncodeError, OutputBasis,
            OutputRows, OutputStack,
        },
        mixer::{Mixer, MixerEncodeError, MixerNewError, MixerState},
        mlp::{Mlp, MlpBlockNewError, MlpEncodeError},
        normalization::{Normalization, NormalizationNewError, ShortcutMode},
        residual::{ResidualConnection, ResidualEncodeError, ResidualNewError, ResidualStream, SublayerInput},
        stream_op::{
            StreamOp, StreamOpEncodeError, StreamOpNewError, StreamOpState,
            ngram_injection::{NGramInjection, NGramInjectionState},
        },
    },
    model_state::{StateAllocationError, StateError, StateTransfer},
    safetensors::{ParameterLoaderError, ParameterTree},
    utils::maybe_mut::MaybeMut,
};

#[derive(Debug, Error)]
pub enum TransformerLayerError<B: Backend> {
    #[error("Backend error: {0}")]
    Backend(#[source] B::Error),
    #[error("Parameter loader error: {0}")]
    ParameterLoader(#[from] ParameterLoaderError<B>),
    #[error("Mixer error: {0}")]
    Mixer(#[from] MixerNewError<B>),
    #[error("Mixer encoding error: {0}")]
    MixerEncode(#[from] MixerEncodeError<B>),
    #[error("MLP error: {0}")]
    MlpBlock(#[from] MlpBlockNewError<B>),
    #[error("MLP encoding error: {0}")]
    MlpEncode(#[from] MlpEncodeError<B>),
    #[error("Normalization error: {0}")]
    Normalization(#[from] NormalizationNewError<B>),
    #[error("Convolution error: {0}")]
    Convolution(#[from] ConvolutionNewError<B>),
    #[error("Linear error: {0}")]
    Linear(#[from] LinearBlockError<B>),
    #[error("Linear encoding error: {0}")]
    LinearEncode(#[from] LinearEncodeError<B>),
    #[error("Residual error: {0}")]
    Residual(#[from] ResidualNewError<B>),
    #[error("Residual encoding error: {0}")]
    ResidualEncode(#[from] ResidualEncodeError<B>),
    #[error("Stream op error: {0}")]
    StreamOp(#[from] StreamOpNewError<B>),
    #[error("Stream op encoding error: {0}")]
    StreamOpEncode(#[from] StreamOpEncodeError<B>),
    #[error("{sublayer} body expects RHT-rotated input and requires pre_norm, conv, or a gated residual connection")]
    UnappliedInputRht {
        sublayer: &'static str,
    },
    #[error("MLP has a query/key/value connection config, but MLPs read a single input")]
    QKVReadIntoMlp,
    #[error("Mixer reads separate query/key/value inputs, which only attention with stacked projections supports")]
    SeparateReadWithoutStackedProjections,
    #[error("Mixer reads separate query/key/value inputs, but its sublayer convolution needs a single input")]
    SeparateReadWithSublayerConv,
    #[error("Output convolutions need their own state, which KV-sharing layers don't have")]
    OutputConvWithSharedState,
}

struct TransformerLayerConv<B: Backend> {
    model_dim: u32,
    pre_conv: SeparableCausalConv<B>,
    kernel_projection: OutputStack<B>,
    post_conv: SeparableCausalConv<B>,
    input_rht: Option<(ActivationTransform<B>, Arc<B::GlobalGpuBuffer>)>,
    coefficient_count: u32,
}

struct Sublayer<B: Backend> {
    pre_norm: Option<Normalization<B>>,
    conv: Option<TransformerLayerConv<B>>,
    post_norm: Option<Normalization<B>>,
    output_conv: Option<StatefulCausalConv<B>>,
    connection: ResidualConnection<B>,
}

pub struct StreamOpStates<B: Backend> {
    prologue: Box<[StreamOpState<B>]>,
    epilogue: Box<[StreamOpState<B>]>,
}

impl<B: Backend> StreamOpStates<B> {
    pub(crate) fn transfer(
        &mut self,
        transfer: &mut StateTransfer<B>,
    ) -> Result<(), StateError<B>> {
        for state in self.prologue.iter_mut().chain(self.epilogue.iter_mut()) {
            match state {
                StreamOpState::NGramInjection(state) => state.transfer(transfer)?,
            }
        }
        Ok(())
    }

    pub fn encode_accept(
        &mut self,
        accepted_indices: &[u32],
        command_buffer: &mut B::Encoder,
    ) -> Result<(), B::Error> {
        for state in self.prologue.iter_mut().chain(self.epilogue.iter_mut()) {
            state.encode_accept(accepted_indices, command_buffer)?;
        }
        Ok(())
    }
}

pub struct LayerState<B: Backend> {
    pub mixer: Box<dyn MixerState<B>>,
    output_conv_states: [Option<CausalConvState<B>>; 2],
}

pub struct TransformerLayer<B: Backend> {
    prologue: Box<[StreamOp<B>]>,
    pub mixer: Box<dyn Mixer<B>>,
    mixer_sublayer: Sublayer<B>,
    pub mlp: Box<dyn Mlp<B>>,
    mlp_sublayer: Sublayer<B>,
    epilogue: Box<[StreamOp<B>]>,
}

impl<B: Backend> TransformerLayerConv<B> {
    async fn new(
        model_dim: u32,
        data_type: DataType,
        input_hadamard_factors: Option<InputRhtParameters<B>>,
        config: &TransformerLayerConvConfig,
        parameter_tree: &ParameterTree<'_, B>,
        context: &B::Context,
    ) -> Result<Self, TransformerLayerError<B>> {
        let pre_conv = SeparableCausalConv::new(
            model_dim,
            config.conv_kernel_size,
            config.conv_group_size,
            data_type,
            &config.conv_config,
            &parameter_tree.subtree("pre_conv"),
            context,
        )
        .await?;
        let post_conv = SeparableCausalConv::new(
            model_dim,
            config.conv_kernel_size,
            config.conv_group_size,
            data_type,
            &config.conv_config,
            &parameter_tree.subtree("post_conv"),
            context,
        )
        .await?;

        let coefficient_count = config.conv_kernel_size * (model_dim / config.conv_group_size);
        let projection_dim = coefficient_count * 2;
        let kernel_projection_tree = parameter_tree.subtree("kernel_projection").subtree("weights");
        let (kernel_projection, _) = OutputStack::load(
            model_dim,
            projection_dim,
            data_type,
            data_type,
            data_type,
            kernel_projection_tree.metadata("spec").map_err(LinearBlockError::from)?,
            &kernel_projection_tree,
            None,
            InputPreparationMode::InLinear,
            InputAccess::Preserve,
            OutputBasis::Original,
            context,
        )
        .await?;

        let input_rht = input_hadamard_factors
            .map(|rht| {
                ActivationTransform::input_rht(context, data_type, rht.hadamard_size, true)
                    .map(|kernel| (kernel, rht.signs))
            })
            .transpose()
            .map_err(TransformerLayerError::Backend)?;

        Ok(Self {
            model_dim,
            pre_conv,
            kernel_projection,
            post_conv,
            input_rht,
            coefficient_count,
        })
    }

    fn encode_pre_convolution(
        &self,
        input: impl BufferRef<B>,
        sequence_length: u32,
        command_buffer: &mut B::Encoder,
    ) -> Result<(B::ScratchBuffer, B::ScratchBuffer), TransformerLayerError<B>> {
        let coefficients = self.kernel_projection.encode_input(
            MatmulA::full_precision(input.subrange(..)),
            sequence_length,
            OutputRows::<&B::ScratchBuffer>::Prefix(2 * self.coefficient_count),
            command_buffer,
        )?;
        let mut output = self
            .pre_conv
            .encode(input, &coefficients, 2 * self.coefficient_count, 0, sequence_length, command_buffer)
            .map_err(TransformerLayerError::Backend)?;
        if let Some((transform, signs)) = &self.input_rht {
            transform.encode_fp_in_place(
                &mut output,
                Some(&**signs),
                None,
                sequence_length,
                self.model_dim,
                command_buffer,
            );
        }
        Ok((output, coefficients))
    }

    fn encode_post_convolution(
        &self,
        input: impl BufferRef<B>,
        coefficients: impl BufferRef<B>,
        sequence_length: u32,
        command_buffer: &mut B::Encoder,
    ) -> Result<B::ScratchBuffer, B::Error> {
        self.post_conv.encode(
            input,
            coefficients,
            2 * self.coefficient_count,
            self.coefficient_count,
            sequence_length,
            command_buffer,
        )
    }
}

impl<B: Backend> Sublayer<B> {
    async fn new(
        model_dim: u32,
        data_type: DataType,
        name: &'static str,
        config: &SublayerConfigCommon,
        mut input_hadamard_factors: Option<InputRhtParameters<B>>,
        residual_config: &AnyResidualConfig,
        layer_parameter_tree: &ParameterTree<'_, B>,
        context: &B::Context,
    ) -> Result<Self, TransformerLayerError<B>> {
        let parameter_tree = layer_parameter_tree.subtree(name);

        let conv = if let Some(conv_config) = &config.conv_config {
            Some(
                TransformerLayerConv::new(
                    model_dim,
                    data_type,
                    input_hadamard_factors.take(),
                    conv_config,
                    &parameter_tree.subtree("conv"),
                    context,
                )
                .await?,
            )
        } else {
            None
        };

        let pre_norm = if let Some(norm_config) = &config.pre_norm_config {
            Some(
                Normalization::new(
                    model_dim,
                    data_type,
                    data_type,
                    input_hadamard_factors.take(),
                    ShortcutMode::None,
                    norm_config,
                    &parameter_tree.subtree("pre_norm"),
                    context,
                )
                .await?,
            )
        } else {
            None
        };

        if input_hadamard_factors.is_some() && !matches!(residual_config, AnyResidualConfig::GatedResidualConfig(_)) {
            return Err(TransformerLayerError::UnappliedInputRht {
                sublayer: name,
            });
        }

        let post_norm = if let Some(norm_config) = &config.post_norm_config {
            Some(
                Normalization::new(
                    model_dim,
                    data_type,
                    data_type,
                    None,
                    ShortcutMode::None,
                    norm_config,
                    &parameter_tree.subtree("post_norm"),
                    context,
                )
                .await?,
            )
        } else {
            None
        };

        let output_conv = if let Some(output_conv_config) = &config.output_conv_config {
            Some(
                StatefulCausalConv::new(
                    model_dim,
                    output_conv_config.kernel_size,
                    None,
                    data_type,
                    output_conv_config.conv_config.has_biases,
                    &parameter_tree.subtree("output_conv"),
                    context,
                )
                .await?,
            )
        } else {
            None
        };

        let connection = ResidualConnection::new(
            residual_config,
            config.connection_config.as_ref(),
            model_dim,
            data_type,
            input_hadamard_factors,
            &parameter_tree.subtree("connection"),
            context,
        )
        .await?;

        Ok(Self {
            pre_norm,
            conv,
            post_norm,
            output_conv,
            connection,
        })
    }

    fn encode(
        &self,
        stream: ResidualStream<B>,
        batch_dim: &BatchTopology<B>,
        command_buffer: &mut B::Encoder,
        output_conv_state: Option<&mut CausalConvState<B>>,
        body: impl FnOnce(SublayerInput<B>, &mut B::Encoder) -> Result<B::ScratchBuffer, TransformerLayerError<B>>,
    ) -> Result<ResidualStream<B>, TransformerLayerError<B>> {
        let row_count = batch_dim.size();
        self.connection.encode(stream, row_count, self.pre_norm.as_ref(), command_buffer, |input, command_buffer| {
            let mut hidden = if let Some(conv) = &self.conv {
                let SublayerInput::Single(hidden) = input else {
                    // Rejected in `TransformerLayer::new`.
                    unreachable!()
                };

                let (conv_output, coefficients) = conv.encode_pre_convolution(&hidden, row_count, command_buffer)?;
                let body_output = body(SublayerInput::Single(conv_output), command_buffer)?;
                conv.encode_post_convolution(&body_output, &coefficients, row_count, command_buffer)
                    .map_err(TransformerLayerError::Backend)?
            } else {
                body(input, command_buffer)?
            };

            if let Some(output_conv) = &self.output_conv {
                let mut output =
                    command_buffer.allocate_scratch((&hidden).size()).map_err(TransformerLayerError::Backend)?;

                output_conv
                    .encode(
                        &hidden,
                        output_conv.channels,
                        None::<(&B::ScratchBuffer, u32)>,
                        output_conv_state,
                        &mut output,
                        output_conv.channels,
                        batch_dim,
                        command_buffer,
                    )
                    .map_err(TransformerLayerError::Backend)?;
                hidden = output;
            }

            if let Some(post_norm) = &self.post_norm {
                hidden = post_norm
                    .encode(&hidden, 0, row_count, None::<&mut B::ScratchBuffer>, command_buffer)
                    .map_err(TransformerLayerError::Backend)?;
            }

            Ok(hidden)
        })
    }
}

impl<B: Backend> TransformerLayer<B> {
    pub async fn new(
        model_dim: u32,
        hidden_dim: u32,
        num_layers: u32,
        layer_index: u32,
        data_type: DataType,
        layer_config: &TransformerLayerConfig,
        residual_config: &AnyResidualConfig,
        parameter_tree: &ParameterTree<'_, B>,
        files: &mut SharedFiles,
        context: &B::Context,
    ) -> Result<Self, TransformerLayerError<B>> {
        if matches!(layer_config.mlp.common.connection_config, Some(AnyConnectionConfig::AttnResQKVReadConfig(_))) {
            return Err(TransformerLayerError::QKVReadIntoMlp);
        }
        let mixer_reads_separately = matches!(
            &layer_config.mixer.common.connection_config,
            Some(AnyConnectionConfig::AttnResQKVReadConfig(config)) if matches!(config.read_mode, QKVReadMode::Separate)
        );
        if mixer_reads_separately
            && !matches!(
                &layer_config.mixer.body_config,
                AnyTokenMixerConfig::AttentionConfig(attention) if attention.stacked_projection_config.is_some()
            )
        {
            return Err(TransformerLayerError::SeparateReadWithoutStackedProjections);
        }
        if mixer_reads_separately && layer_config.mixer.common.conv_config.is_some() {
            return Err(TransformerLayerError::SeparateReadWithSublayerConv);
        }
        if layer_config.kv_source_layer_index.is_some()
            && (layer_config.mixer.common.output_conv_config.is_some()
                || layer_config.mlp.common.output_conv_config.is_some())
        {
            return Err(TransformerLayerError::OutputConvWithSharedState);
        }

        let prologue_params = parameter_tree.subtree("prologue");
        let mut prologue = Vec::with_capacity(layer_config.prologue_configs.len());
        for (i, cfg) in layer_config.prologue_configs.iter().enumerate() {
            prologue.push(
                StreamOp::new(
                    model_dim,
                    layer_index,
                    num_layers,
                    data_type,
                    cfg,
                    residual_config,
                    prologue_params.subtree(&i.to_string()),
                    files,
                    context,
                )
                .await?,
            );
        }
        let prologue = prologue.into_boxed_slice();

        let epilogue_params = parameter_tree.subtree("epilogue");
        let mut epilogue = Vec::with_capacity(layer_config.epilogue_configs.len());
        for (i, cfg) in layer_config.epilogue_configs.iter().enumerate() {
            epilogue.push(
                StreamOp::new(
                    model_dim,
                    layer_index,
                    num_layers,
                    data_type,
                    cfg,
                    residual_config,
                    epilogue_params.subtree(&i.to_string()),
                    files,
                    context,
                )
                .await?,
            );
        }
        let epilogue = epilogue.into_boxed_slice();

        let (mixer, mixer_hadamard_factors) = <dyn Mixer<B>>::new(
            model_dim,
            data_type,
            layer_config.rope_config.as_ref(),
            &layer_config.mixer.body_config,
            &parameter_tree.subtree("mixer").subtree("body"),
            context,
        )
        .await?;
        let mixer_sublayer = Sublayer::new(
            model_dim,
            data_type,
            "mixer",
            &layer_config.mixer.common,
            mixer_hadamard_factors,
            residual_config,
            parameter_tree,
            context,
        )
        .await?;

        let (mlp, mlp_hadamard_factors) = <dyn Mlp<B>>::new(
            model_dim,
            layer_config.hidden_dim.unwrap_or(hidden_dim),
            data_type,
            &layer_config.mlp.body_config,
            &parameter_tree.subtree("mlp").subtree("body"),
            context,
        )
        .await?;
        let mlp_sublayer = Sublayer::new(
            model_dim,
            data_type,
            "mlp",
            &layer_config.mlp.common,
            mlp_hadamard_factors,
            residual_config,
            parameter_tree,
            context,
        )
        .await?;

        Ok(Self {
            prologue,
            mixer,
            mixer_sublayer,
            mlp,
            mlp_sublayer,
            epilogue,
        })
    }

    pub fn create_stream_op_states(
        &self,
        context: &B::Context,
    ) -> Result<StreamOpStates<B>, B::Error> {
        Ok(StreamOpStates {
            prologue: self
                .prologue
                .iter()
                .filter_map(|op| op.create_empty_state(context).transpose())
                .collect::<Result<_, _>>()?,
            epilogue: self
                .epilogue
                .iter()
                .filter_map(|op| op.create_empty_state(context).transpose())
                .collect::<Result<_, _>>()?,
        })
    }

    pub fn has_ngram_embeddings(&self) -> bool {
        self.prologue.iter().chain(self.epilogue.iter()).any(|op| op.as_ngram_injection().is_some())
    }

    pub fn ngram_injections<'a, 's>(
        &'a self,
        states: &'s mut StreamOpStates<B>,
    ) -> impl Iterator<Item = (&'a NGramInjection<B>, &'s mut NGramInjectionState<B>)> {
        self.prologue.iter().chain(self.epilogue.iter()).filter_map(StreamOp::as_ngram_injection).zip(
            states.prologue.iter_mut().chain(states.epilogue.iter_mut()).map(|state| match state {
                StreamOpState::NGramInjection(state) => state,
            }),
        )
    }

    pub fn speculation_supported(&self) -> bool {
        self.mixer.speculation_supported()
            && self.prologue.iter().chain(self.epilogue.iter()).all(StreamOp::speculation_supported)
    }

    pub fn encode(
        &self,
        mut stream: ResidualStream<B>,
        per_layer_inputs: Option<impl BufferRef<B>>,
        batch_dim: &BatchTopology<B>,
        state: Option<(MaybeMut<LayerState<B>>, Option<&mut StreamOpStates<B>>)>,
        command_buffer: &mut B::Encoder,
    ) -> Result<ResidualStream<B>, TransformerLayerError<B>> {
        let (state, mut stream_op_states) = match state {
            Some((mixer_state, stream_op_states)) => (Some(mixer_state), stream_op_states),
            None => (None, None),
        };

        let mut prologue_states = stream_op_states.as_deref_mut().into_iter().flat_map(|states| &mut states.prologue);
        for op in &self.prologue {
            let op_state = op.as_ngram_injection().and_then(|_| prologue_states.next());
            stream = op.encode(stream, batch_dim, per_layer_inputs, op_state, command_buffer)?;
        }

        let (mixer_state, mixer_conv_state, mlp_conv_state) = match state {
            Some(MaybeMut::Mut(LayerState {
                mixer,
                output_conv_states: [mixer_conv_state, mlp_conv_state],
            })) => {
                assert_eq!(mixer_conv_state.is_some(), self.mixer_sublayer.output_conv.is_some());
                assert_eq!(mlp_conv_state.is_some(), self.mlp_sublayer.output_conv.is_some());

                (Some(MaybeMut::Mut(mixer.as_mut())), mixer_conv_state.as_mut(), mlp_conv_state.as_mut())
            },
            Some(MaybeMut::Const(state)) => (Some(MaybeMut::Const(state.mixer.as_ref())), None, None),
            None => (None, None, None),
        };

        stream = self.mixer_sublayer.encode(
            stream,
            batch_dim,
            command_buffer,
            mixer_conv_state,
            |hidden, command_buffer| Ok(self.mixer.encode(hidden, batch_dim, mixer_state, command_buffer)?),
        )?;

        stream =
            self.mlp_sublayer.encode(stream, batch_dim, command_buffer, mlp_conv_state, |hidden, command_buffer| {
                let SublayerInput::Single(hidden) = hidden else {
                    // Rejected in `TransformerLayer::new`.
                    unreachable!()
                };

                Ok(self.mlp.encode(hidden, batch_dim, command_buffer)?)
            })?;

        let mut epilogue_states = stream_op_states.into_iter().flat_map(|states| &mut states.epilogue);
        for op in &self.epilogue {
            let op_state = op.as_ngram_injection().and_then(|_| epilogue_states.next());
            stream = op.encode(stream, batch_dim, per_layer_inputs, op_state, command_buffer)?;
        }

        Ok(stream)
    }

    pub fn create_empty_state(
        &self,
        max_context_length: Option<u32>,
        context: &B::Context,
    ) -> Result<LayerState<B>, StateAllocationError<B>> {
        Ok(LayerState {
            mixer: self.mixer.create_empty_state(max_context_length, context)?,
            output_conv_states: [
                self.mixer_sublayer
                    .output_conv
                    .as_ref()
                    .map(|conv| conv.create_state(context).map_err(StateAllocationError::Backend))
                    .transpose()?,
                self.mlp_sublayer
                    .output_conv
                    .as_ref()
                    .map(|conv| conv.create_state(context).map_err(StateAllocationError::Backend))
                    .transpose()?,
            ],
        })
    }
}

impl<B: Backend> LayerState<B> {
    pub(crate) fn transfer(
        &mut self,
        transfer: &mut StateTransfer<B>,
    ) -> Result<(), StateError<B>> {
        self.mixer.transfer(transfer)?;
        for state in self.output_conv_states.iter_mut().flatten() {
            state.transfer(transfer)?;
        }
        Ok(())
    }

    pub fn encode_accept(
        &mut self,
        batch_dim: &BatchTopology<B>,
        accepted_indices: &[u32],
        command_buffer: &mut B::Encoder,
    ) -> Result<(), B::Error> {
        self.mixer.encode_accept(batch_dim, accepted_indices, command_buffer)?;
        for state in self.output_conv_states.iter_mut().flatten() {
            state.encode_accept(batch_dim, accepted_indices, command_buffer);
        }

        Ok(())
    }
}
