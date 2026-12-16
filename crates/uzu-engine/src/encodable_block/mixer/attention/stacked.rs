use crate::{
    backends::common::{
        Backend, BufferMut, BufferRef, CommandBufferEncoding, Encoder, GpuBuffer, Kernels, Subbuffer,
        kernel::{AttentionRelativeLogitsKernel, attention::TokenLogitBiasConfig, matmul::MatmulA},
    },
    config::token_mixer::attention::{
        AttentionConfig, L2ClipConfig, LogScalingConfig, ProjectionLayout, StackedProjectionConfig,
    },
    data_type::DataType,
    encodable_block::{
        convolution::StatefulCausalConv,
        linear::{InputAccess, InputPreparationMode, Linear, LinearBlockError, OutputBasis, OutputRows, OutputStack},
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
    relative_logits: <B::Kernels as Kernels<B>>::AttentionRelativeLogitsKernel,
    key_value_projections: Option<[OutputStack<B>; 2]>,
    key_value_sources: [KeyValueSource; 2],
    convs: [StatefulCausalConv<B>; 2],
}

pub struct StackedProjections<B: Backend> {
    pub query: B::ScratchBuffer,
    key_values: KeyValueProjections<B>,
}

enum KeyValueProjections<B: Backend> {
    QueryRows([u32; 2]),
    Separate([B::ScratchBuffer; 2]),
}

impl<B: Backend> StackedProjection<B> {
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
        if !config.has_sinks || !config.has_gate || config.is_kv_sharing {
            return Err(AttentionNewError::UnsupportedConfiguration(
                "stacked projections need sinks, a gate, and their own keys and values",
            ));
        }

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
                    let projection_tree = projections_tree.subtree(&index.to_string());
                    let weights_tree = projection_tree.subtree("weights");
                    let (projection, _) = OutputStack::load(
                        hidden_dim,
                        projection_dim,
                        data_type,
                        data_type,
                        data_type,
                        weights_tree.metadata("spec").map_err(LinearBlockError::from)?,
                        &weights_tree,
                        config.has_qkvg_biases.then_some(&projection_tree),
                        InputPreparationMode::InLinear,
                        InputAccess::Preserve,
                        OutputBasis::Original,
                        context,
                    )
                    .await?;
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

        let mut convs = Vec::with_capacity(2);
        for name in ["key_conv", "value_conv"] {
            convs.push(
                StatefulCausalConv::new(
                    key_value_dim,
                    kernel_size,
                    key_value_projections.is_some().then_some(config.head_dim),
                    data_type,
                    stacked_config.key_value_conv_config.conv_config.has_biases,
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
        let relative_logits = <B::Kernels as Kernels<B>>::AttentionRelativeLogitsKernel::new(
            context,
            data_type,
            num_heads,
            relative_channels,
            config.log_scaling_config.is_some(),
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
        command_buffer: &mut Encoder<B>,
    ) -> Result<StackedProjections<B>, AttentionEncodeError<B>> {
        let Some([key_projection, value_projection]) = &self.key_value_projections else {
            let (hidden, row_count, key_value_rows) = match hidden {
                SublayerInput::Single(hidden) => (hidden, row_count, [0, 0]),
                SublayerInput::StackedQkv(hidden) => (hidden, 3 * row_count, [row_count, 2 * row_count]),
            };
            return Ok(StackedProjections {
                query: query_projection.encode(hidden, row_count, command_buffer)?,
                key_values: KeyValueProjections::QueryRows(key_value_rows),
            });
        };
        let (hidden, [key_offset, value_offset]) = match hidden {
            SublayerInput::Single(hidden) => (hidden, [0, 0]),
            SublayerInput::StackedQkv(hidden) => {
                let block_size = (&hidden).size() / 3;
                (hidden, [block_size, 2 * block_size])
            },
        };
        let mut project = |projection: &OutputStack<B>, offset| {
            projection.encode_input(
                MatmulA::FullPrecision {
                    values: &hidden,
                    offset,
                },
                row_count,
                OutputRows::<&B::ScratchBuffer>::Prefix(self.key_value_sources[0].row_stride),
                command_buffer,
            )
        };
        let key_values = [project(key_projection, key_offset)?, project(value_projection, value_offset)?];
        Ok(StackedProjections {
            query: query_projection.encode(hidden, row_count, command_buffer)?,
            key_values: KeyValueProjections::Separate(key_values),
        })
    }

    pub fn encode_key_values(
        &self,
        projections: &StackedProjections<B>,
        mut state: Option<&mut KeyValueConvState<B>>,
        row_count: u32,
        command_buffer: &mut Encoder<B>,
    ) -> Result<B::ScratchBuffer, B::Error> {
        let element_size = self.data_type.size_in_bytes();
        let output_row_stride = 2 * self.key_value_dim;
        let mut key_values =
            command_buffer.allocate_scratch_for_shape(&[row_count, output_row_stride], self.data_type)?;
        for (index, (source, conv)) in self.key_value_sources.iter().zip(&self.convs).enumerate() {
            let (input, row_offset) = match &projections.key_values {
                KeyValueProjections::Separate(key_values) => (&key_values[index], 0),
                KeyValueProjections::QueryRows(rows) => (&projections.query, rows[index]),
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
            )?;
        }
        Ok(key_values)
    }

    pub fn encode_relative_logits(
        &self,
        projections: &StackedProjections<B>,
        row_count: u32,
        position_offset: u32,
        log_scaling: Option<&LogScalingConfig>,
        command_buffer: &mut Encoder<B>,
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
            log_scaling.map(|_| position_offset),
            log_scaling.map(|log_scaling| log_scaling.alpha),
            log_scaling.map(|log_scaling| log_scaling.position_floor),
            command_buffer,
        );
        Ok(output)
    }

    pub fn sinks<'a>(
        &self,
        projections: &'a StackedProjections<B>,
    ) -> Subbuffer<'a, dyn GpuBuffer<B>, false> {
        (&projections.query as &dyn GpuBuffer<B>).subrange(self.sink_offset as usize * self.data_type.size_in_bytes()..)
    }
}

pub struct KeyValueConvState<B: Backend> {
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
