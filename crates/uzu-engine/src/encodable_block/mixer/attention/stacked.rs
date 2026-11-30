use crate::{
    backends::common::{
        Backend, BufferMut, BufferRef, CommandBuffer, CommandBufferEncoding, Context, CpuBuffer, GlobalBufferCpuGpu,
        Kernels,
        kernel::{
            AttentionKeyValueConvAcceptKernel, AttentionKeyValueConvKernel, AttentionRelativeStatesKernel,
            attention::{TokenLogitBias, TokenLogitBiasConfig},
        },
    },
    config::token_mixer::attention::{AttentionConfig, L2ClipConfig, ProjectionLayout, StackedProjectionConfig},
    data_type::DataType,
    encodable_block::{
        linear::Linear,
        mixer::attention::{AttentionEncodeError, AttentionNewError},
        residual::SublayerInput,
    },
    safetensors::ParameterTree,
    utils::size_for_shape::size_for_shape,
};

/// Where the key or value states, and their per-token convolution taps, sit in a projection output.
#[derive(Clone, Copy)]
struct KeyValueSource {
    row_stride: u32,
    states_offset: u32,
    taps_offset: Option<u32>,
}

struct KeyValueConv<B: Backend> {
    weights: B::GlobalGpuBuffer,
    biases: Option<B::GlobalGpuBuffer>,
}

/// The projection-side parts of an attention with stacked projections: per-token sinks, a relative
/// position bias, and causal convolutions over keys and values.
///
/// The query stack, the main attention projection, has columns
/// `[queries | gate | relative states | sink logits]`, followed by `[keys | values]` for
/// `ProjectionLayout::StackedQueryFirst`. `ProjectionLayout::GroupedWithConvTaps` instead has
/// separate key and value projections with columns `[states | convolution taps]`.
pub struct StackedProjection<B: Backend> {
    data_type: DataType,
    num_heads: u32,
    key_value_dim: u32,
    query_stack_dim: u32,
    relative_offset: u32,
    sink_offset: u32,
    relative_channels: u32,
    relative_extent: u32,
    relative_clip: L2ClipConfig,
    relative_profiles: B::GlobalGpuBuffer,
    relative_states: <B::Kernels as Kernels>::AttentionRelativeStatesKernel,
    key_value_projections: Option<[Box<dyn Linear<B>>; 2]>,
    key_value_sources: [KeyValueSource; 2],
    convs: [KeyValueConv<B>; 2],
    kernel_size: u32,
    conv: <B::Kernels as Kernels>::AttentionKeyValueConvKernel,
    stateless_conv: <B::Kernels as Kernels>::AttentionKeyValueConvKernel,
    log_scaling: Option<(f32, u32)>,
}

/// Projection outputs of one encode.
pub struct StackedProjections<B: Backend> {
    pub query: B::ScratchBuffer,
    /// Projections of the key and value inputs; `None` when keys and values are read from `query`.
    key_values: Option<[B::ScratchBuffer; 2]>,
}

impl<B: Backend> StackedProjection<B> {
    /// The output dimension of the query stack.
    pub fn query_stack_dim(
        config: &AttentionConfig,
        stacked_config: &StackedProjectionConfig,
    ) -> u32 {
        let query_dim = config.num_heads * config.head_dim;
        let key_value_dim = config.num_groups * config.head_dim;
        let shared_dim =
            2 * query_dim + config.num_heads * stacked_config.relative_bias_config.num_channels + config.num_heads;
        match stacked_config.layout {
            ProjectionLayout::StackedQueryFirst => shared_dim + 2 * key_value_dim,
            ProjectionLayout::GroupedWithConvTaps => shared_dim,
        }
    }

    pub async fn new(
        hidden_dim: u32,
        data_type: DataType,
        config: &AttentionConfig,
        stacked_config: &StackedProjectionConfig,
        parameter_tree: &ParameterTree<'_, B>,
        context: &B::Context,
    ) -> Result<Self, AttentionNewError<B>> {
        assert!(
            config.has_sinks && config.has_gate && !config.is_kv_sharing,
            "stacked projections always project per-token sinks and a gate, and their own keys and values"
        );

        let num_heads = config.num_heads;
        let query_dim = num_heads * config.head_dim;
        let key_value_dim = config.num_groups * config.head_dim;
        let relative_config = &stacked_config.relative_bias_config;
        let relative_channels = relative_config.num_channels;
        let relative_extent = relative_config.extent;
        let kernel_size = stacked_config.key_value_conv_config.kernel_size;
        let query_stack_dim = Self::query_stack_dim(config, stacked_config);
        let relative_offset = 2 * query_dim;
        let sink_offset = relative_offset + num_heads * relative_channels;

        let (key_value_projections, key_value_sources) = match stacked_config.layout {
            ProjectionLayout::StackedQueryFirst => {
                let keys_offset = sink_offset + num_heads;
                let source = |states_offset| KeyValueSource {
                    row_stride: query_stack_dim,
                    states_offset,
                    taps_offset: None,
                };
                (None, [source(keys_offset), source(keys_offset + key_value_dim)])
            },
            ProjectionLayout::GroupedWithConvTaps => {
                let projection_dim = key_value_dim + config.num_groups * kernel_size;
                let projections_tree = parameter_tree.subtree("key_value_projections");
                let mut projections = Vec::with_capacity(2);
                for index in 0..2 {
                    let (projection, input_hadamard_factors) = <dyn Linear<B>>::new_with_input_rht(
                        hidden_dim,
                        projection_dim,
                        data_type,
                        config.has_qkvg_biases,
                        &projections_tree.subtree(&index.to_string()),
                        context,
                    )
                    .await?;
                    // The sublayer can apply only one set of input Hadamard factors, which goes to the
                    // query stack.
                    assert!(
                        input_hadamard_factors.is_none(),
                        "input Hadamard transforms on key/value projections are unsupported"
                    );
                    projections.push(projection);
                }
                let source = KeyValueSource {
                    row_stride: projection_dim,
                    states_offset: 0,
                    taps_offset: Some(key_value_dim),
                };
                let projections: [_; 2] = projections.try_into().unwrap_or_else(|_| unreachable!());
                (Some(projections), [source, source])
            },
        };

        let conv_config = &stacked_config.key_value_conv_config.conv_config;
        let mut convs = Vec::with_capacity(2);
        for name in ["key_conv", "value_conv"] {
            let tree = parameter_tree.subtree(name);
            convs.push(KeyValueConv {
                weights: tree.read_buffer("weights", &[key_value_dim, kernel_size], DataType::F32).await?,
                biases: if conv_config.has_biases {
                    Some(tree.read_buffer("biases", &[key_value_dim], DataType::F32).await?)
                } else {
                    None
                },
            });
        }
        let convs: [_; 2] = convs.try_into().unwrap_or_else(|_| unreachable!());
        let new_conv = |has_state| {
            <B::Kernels as Kernels>::AttentionKeyValueConvKernel::new(
                context,
                data_type,
                key_value_dim,
                kernel_size,
                config.head_dim,
                key_value_projections.is_some(),
                conv_config.has_biases,
                has_state,
            )
            .map_err(AttentionNewError::Backend)
        };
        let conv = new_conv(true)?;
        let stateless_conv = new_conv(false)?;

        let relative_profiles = parameter_tree
            .read_buffer("relative_profiles", &[relative_channels, relative_extent], DataType::F32)
            .await?;
        let log_scaling = config.log_scaling_config.as_ref().map(|config| (config.alpha, config.position_floor));
        let relative_states = <B::Kernels as Kernels>::AttentionRelativeStatesKernel::new(
            context,
            data_type,
            num_heads,
            relative_channels,
            log_scaling.is_some(),
        )
        .map_err(AttentionNewError::Backend)?;

        Ok(Self {
            data_type,
            num_heads,
            key_value_dim,
            query_stack_dim,
            relative_offset,
            sink_offset,
            relative_channels,
            relative_extent,
            relative_clip: relative_config.clip_config.clone(),
            relative_profiles,
            relative_states,
            key_value_projections,
            key_value_sources,
            convs,
            kernel_size,
            conv,
            stateless_conv,
            log_scaling,
        })
    }

    pub fn token_logit_bias_config(&self) -> TokenLogitBiasConfig {
        TokenLogitBiasConfig {
            sink_row_stride: self.query_stack_dim,
            relative_channels: self.relative_channels,
            relative_extent: self.relative_extent,
        }
    }

    pub fn key_value_dim(&self) -> u32 {
        self.key_value_dim
    }

    pub fn kernel_size(&self) -> u32 {
        self.kernel_size
    }

    pub fn project(
        &self,
        query_projection: &dyn Linear<B>,
        hidden: SublayerInput<B>,
        row_count: u32,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<StackedProjections<B>, AttentionEncodeError<B>> {
        let (query, key, value) = match hidden {
            SublayerInput::Single(hidden) => {
                if self.key_value_projections.is_none() {
                    return Ok(StackedProjections {
                        query: query_projection.encode(hidden, row_count, command_buffer)?,
                        key_values: None,
                    });
                }
                // Projections consume their input.
                let mut copy = || {
                    let mut copy =
                        command_buffer.allocate_scratch((&hidden).size()).map_err(AttentionEncodeError::Backend)?;
                    command_buffer.encode_copy(&hidden, &mut copy);
                    Ok::<_, AttentionEncodeError<B>>(copy)
                };
                let (key, value) = (copy()?, copy()?);
                (hidden, key, value)
            },
            SublayerInput::Separate {
                query,
                key,
                value,
            } => (query, key, value),
        };
        let [key_projection, value_projection] = match &self.key_value_projections {
            Some([key_projection, value_projection]) => [key_projection.as_ref(), value_projection.as_ref()],
            None => [query_projection, query_projection],
        };
        Ok(StackedProjections {
            query: query_projection.encode(query, row_count, command_buffer)?,
            key_values: Some([
                key_projection.encode(key, row_count, command_buffer)?,
                value_projection.encode(value, row_count, command_buffer)?,
            ]),
        })
    }

    /// Convolves the projected keys and values into `[row_count, 2 * key_value_dim]`, keys first.
    ///
    /// With `state`, the convolution continues from its tail and records the suffix for
    /// `KeyValueConvState::encode_accept`. Without, the history is zero.
    pub fn encode_key_values(
        &self,
        projections: &StackedProjections<B>,
        mut state: Option<&mut KeyValueConvState<B>>,
        row_count: u32,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<B::ScratchBuffer, B::Error> {
        let element_size = self.data_type.size_in_bytes();
        let output_row_stride = 2 * self.key_value_dim;
        let mut key_values =
            command_buffer.allocate_scratch_for_shape(&[row_count, output_row_stride], self.data_type)?;
        let kernel = if state.is_some() {
            &self.conv
        } else {
            &self.stateless_conv
        };
        for (index, (source, conv)) in self.key_value_sources.iter().zip(&self.convs).enumerate() {
            let input = projections.key_values.as_ref().map_or(&projections.query, |key_values| &key_values[index]);
            let states = input.subrange(source.states_offset as usize * element_size..);
            kernel.encode(
                states,
                source.taps_offset.map(|offset| input.subrange(offset as usize * element_size..)),
                &conv.weights,
                conv.biases.as_ref(),
                state.as_deref().map(|state| &state.tails[index]),
                (&mut key_values).subrange_mut(index * self.key_value_dim as usize * element_size..),
                row_count,
                source.row_stride,
                source.taps_offset.map(|_| source.row_stride),
                output_row_stride,
                command_buffer,
            );
            if let Some(state) = state.as_deref_mut() {
                state.advance.encode(&mut state.tails[index], states, row_count, source.row_stride, command_buffer);
            }
        }
        Ok(key_values)
    }

    /// Prepares the relative states of `projections` for `TokenLogitBias::relative_states`.
    ///
    /// `position_offset` is the absolute position of the first row.
    pub fn encode_relative_states(
        &self,
        projections: &StackedProjections<B>,
        row_count: u32,
        position_offset: u32,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<B::ScratchBuffer, B::Error> {
        let mut output = command_buffer
            .allocate_scratch_for_shape(&[row_count, self.num_heads, self.relative_channels], DataType::F32)?;
        self.relative_states.encode(
            (&projections.query).subrange(self.relative_offset as usize * self.data_type.size_in_bytes()..),
            &mut output,
            row_count,
            self.query_stack_dim,
            self.relative_clip.threshold,
            self.relative_clip.epsilon,
            self.log_scaling.map(|_| position_offset),
            self.log_scaling.map(|(alpha, _)| alpha),
            self.log_scaling.map(|(_, position_floor)| position_floor),
            command_buffer,
        );
        Ok(output)
    }

    pub fn token_logit_bias<'a>(
        &'a self,
        projections: &'a StackedProjections<B>,
        relative_states: &'a B::ScratchBuffer,
    ) -> TokenLogitBias<'a, B, impl BufferRef<Backend = B> + 'a> {
        TokenLogitBias {
            sinks: (&projections.query).subrange(self.sink_offset as usize * self.data_type.size_in_bytes()..),
            relative_states: relative_states.subrange(..),
            relative_profiles: &self.relative_profiles,
        }
    }
}

/// History of the key and value convolutions of a `StackedProjection`.
pub struct KeyValueConvState<B: Backend> {
    /// Per keys and values, the last `kernel_size - 1` inputs, `[kernel_size - 1, key_value_dim]` f32, oldest
    /// first.
    // Advanced during encode rather than on accept, so it needs no copy of the suffix. That's only correct because
    // a flat suffix is always accepted whole, which `AttentionState::encode_accept` asserts.
    tails: [B::GlobalGpuBuffer; 2],
    advance: <B::Kernels as Kernels>::AttentionKeyValueConvAdvanceKernel,
}

impl<B: Backend> KeyValueConvState<B> {
    pub fn new(
        stacked: &StackedProjection<B>,
        context: &B::Context,
    ) -> Result<Self, B::Error> {
        let channels = stacked.key_value_dim();
        let kernel_size = stacked.kernel_size();
        let new_tail = || {
            // The first encode reads the tail, so it has to start as zero history.
            let mut tail =
                context.create_buffer_cpu_gpu(size_for_shape(&[kernel_size - 1, channels], DataType::F32))?;
            tail.as_slice_mut::<u8>().fill(0);
            tail.handoff()
        };
        Ok(Self {
            tails: [new_tail()?, new_tail()?],
            advance: <B::Kernels as Kernels>::AttentionKeyValueConvAdvanceKernel::new(
                context,
                stacked.data_type,
                channels,
                kernel_size,
            )?,
        })
    }
}
