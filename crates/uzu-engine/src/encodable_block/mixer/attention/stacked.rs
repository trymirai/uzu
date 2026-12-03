use crate::{
    backends::common::{
        Backend, BufferMut, BufferRef, CommandBuffer, CommandBufferEncoding, Kernels,
        kernel::{
            AttentionRelativeLogitsKernel,
            attention::{TokenLogitBias, TokenLogitBiasConfig},
        },
    },
    config::token_mixer::attention::{AttentionConfig, L2ClipConfig, ProjectionLayout, StackedProjectionConfig},
    data_type::DataType,
    encodable_block::{
        convolution::StatefulCausalConv,
        linear::Linear,
        mixer::attention::{AttentionEncodeError, AttentionNewError},
        residual::SublayerInput,
    },
    safetensors::ParameterTree,
};

#[derive(Clone, Copy)]
struct KeyValueSource {
    row_stride: u32,
    states_offset: u32,
    taps_offset: Option<u32>,
}

pub struct StackedProjection<B: Backend> {
    data_type: DataType,
    num_heads: u32,
    key_value_dim: u32,
    query_stack_dim: u32,
    relative_offset: u32,
    sink_offset: u32,
    relative_extent: u32,
    relative_clip: L2ClipConfig,
    relative_profiles: B::GlobalGpuBuffer,
    relative_logits: <B::Kernels as Kernels>::AttentionRelativeLogitsKernel,
    key_value_projections: Option<[Box<dyn Linear<B>>; 2]>,
    key_value_sources: [KeyValueSource; 2],
    convs: [StatefulCausalConv<B>; 2],
    log_scaling: Option<(f32, u32)>,
}

pub struct StackedProjections<B: Backend> {
    pub query: B::ScratchBuffer,
    key_values: Option<[B::ScratchBuffer; 2]>,
    key_value_rows: [u32; 2],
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
            convs.push(
                StatefulCausalConv::new(
                    key_value_dim,
                    kernel_size,
                    config.head_dim,
                    key_value_projections.is_some(),
                    data_type,
                    conv_config,
                    &parameter_tree.subtree(name),
                    context,
                )
                .await?,
            );
        }
        let convs: [_; 2] = convs.try_into().unwrap_or_else(|_| unreachable!());

        let relative_profiles = parameter_tree
            .read_buffer("relative_profiles", &[relative_channels, relative_extent], DataType::F32)
            .await?;
        let log_scaling = config.log_scaling_config.as_ref().map(|config| (config.alpha, config.position_floor));
        let relative_logits = <B::Kernels as Kernels>::AttentionRelativeLogitsKernel::new(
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
            relative_extent,
            relative_clip: relative_config.clip_config.clone(),
            relative_profiles,
            relative_logits,
            key_value_projections,
            key_value_sources,
            convs,
            log_scaling,
        })
    }

    pub fn token_logit_bias_config(&self) -> TokenLogitBiasConfig {
        TokenLogitBiasConfig {
            sink_row_stride: self.query_stack_dim,
            relative_extent: self.relative_extent,
        }
    }

    pub fn key_value_dim(&self) -> u32 {
        self.key_value_dim
    }

    pub fn project(
        &self,
        query_projection: &dyn Linear<B>,
        hidden: SublayerInput<B>,
        row_count: u32,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<StackedProjections<B>, AttentionEncodeError<B>> {
        let Some([key_projection, value_projection]) = &self.key_value_projections else {
            let (hidden, row_count, key_value_rows) = match hidden {
                SublayerInput::Single(hidden) => (hidden, row_count, [0, 0]),
                SublayerInput::StackedQkv(hidden) => (hidden, 3 * row_count, [row_count, 2 * row_count]),
            };
            return Ok(StackedProjections {
                query: query_projection.encode(hidden, row_count, command_buffer)?,
                key_values: None,
                key_value_rows,
            });
        };
        // TODO(perf): We could skip this copy with a borrowing `Linear::encode` (same as for ngram injections).
        let (hidden, block_size, key_block, value_block) = match hidden {
            SublayerInput::Single(hidden) => {
                let size = (&hidden).size();
                (hidden, size, 0, 0)
            },
            SublayerInput::StackedQkv(hidden) => {
                let size = (&hidden).size() / 3;
                (hidden, size, 1, 2)
            },
        };
        let mut copy = |block: usize| {
            let mut copy = command_buffer.allocate_scratch(block_size).map_err(AttentionEncodeError::Backend)?;
            command_buffer.encode_copy((&hidden).subrange(block * block_size..(block + 1) * block_size), &mut copy);
            Ok::<_, AttentionEncodeError<B>>(copy)
        };
        let (key, value) = (copy(key_block)?, copy(value_block)?);
        Ok(StackedProjections {
            query: query_projection.encode(hidden, row_count, command_buffer)?,
            key_values: Some([
                key_projection.encode(key, row_count, command_buffer)?,
                value_projection.encode(value, row_count, command_buffer)?,
            ]),
            key_value_rows: [0, 0],
        })
    }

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
        for (index, (source, conv)) in self.key_value_sources.iter().zip(&self.convs).enumerate() {
            let (input, row_offset) = match &projections.key_values {
                Some(key_values) => (&key_values[index], 0),
                None => (&projections.query, projections.key_value_rows[index]),
            };
            let offset = |column: u32| (row_offset * source.row_stride + column) as usize * element_size;
            conv.encode(
                input.subrange(offset(source.states_offset)..),
                source.row_stride,
                source.taps_offset.map(|taps| (input.subrange(offset(taps)..), source.row_stride)),
                state.as_deref_mut().map(|state| &mut state.tails[index]),
                (&mut key_values).subrange_mut(index * self.key_value_dim as usize * element_size..),
                output_row_stride,
                row_count,
                command_buffer,
            );
        }
        Ok(key_values)
    }

    pub fn encode_relative_logits(
        &self,
        projections: &StackedProjections<B>,
        row_count: u32,
        position_offset: u32,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<B::ScratchBuffer, B::Error> {
        let mut output = command_buffer
            .allocate_scratch_for_shape(&[row_count, self.num_heads, self.relative_extent], DataType::BF16)?;
        self.relative_logits.encode(
            (&projections.query).subrange(self.relative_offset as usize * self.data_type.size_in_bytes()..),
            &self.relative_profiles,
            &mut output,
            row_count,
            self.query_stack_dim,
            self.relative_extent,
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
        &self,
        projections: &'a StackedProjections<B>,
        relative_logits: &'a B::ScratchBuffer,
    ) -> TokenLogitBias<impl BufferRef<Backend = B> + 'a> {
        TokenLogitBias {
            sinks: (&projections.query).subrange(self.sink_offset as usize * self.data_type.size_in_bytes()..),
            relative_logits: relative_logits.subrange(..),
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
}

impl<B: Backend> KeyValueConvState<B> {
    pub fn new(
        stacked: &StackedProjection<B>,
        context: &B::Context,
    ) -> Result<Self, B::Error> {
        let [key_conv, value_conv] = &stacked.convs;
        Ok(Self {
            tails: [key_conv.create_tail(context)?, value_conv.create_tail(context)?],
        })
    }
}
