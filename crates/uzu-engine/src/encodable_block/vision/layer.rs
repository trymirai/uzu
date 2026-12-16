use thiserror::Error;

use crate::{
    backends::{
        Backend,
        common::{CommandBufferEncoding, Encoder, Kernels, kernel::TensorAddScaleKernel},
    },
    config::{
        token_mixer::attention::AttentionConfig,
        vision::{AxisOrder, VisionLayerConfig, VisionRoPEConfig},
    },
    data_type::DataType,
    encodable_block::{
        batch_topology::BatchTopology,
        linear::{Linear, LinearBlockError},
        mixer::{
            Mixer, MixerEncodeError,
            attention::{
                Attention, AttentionNewError,
                rope::{RoPE, RoPEAxes},
            },
        },
        mlp::{MlpEncodeError, UngatedMlp, UngatedMlpNewError},
        normalization::{Normalization, NormalizationNewError, ShortcutMode},
        residual::SublayerInput,
        vision::{
            head_padding::{HeadPaddedLinear, PaddedSide, linear_rows_count},
            layer_scale::{LayerScale, LayerScaleNewError},
        },
    },
    safetensors::ParameterTree,
};

#[derive(Debug, Error)]
pub enum VisionLayerNewError<B: Backend> {
    #[error("Attention error: {0}")]
    Attention(#[from] AttentionNewError<B>),
    #[error("Backend error: {0}")]
    Backend(#[source] B::Error),
    #[error(
        "Vision RoPE dimension {rope_dim} must be a positive multiple of 4 at most equal to the attention head width {head_dim}"
    )]
    InvalidRoPEDimension {
        rope_dim: u32,
        head_dim: u32,
    },
    #[error("Layer scale error: {0}")]
    LayerScale(#[from] LayerScaleNewError<B>),
    #[error("Linear error: {0}")]
    Linear(#[from] LinearBlockError<B>),
    #[error("Normalization error: {0}")]
    Normalization(#[from] NormalizationNewError<B>),
    #[error("MLP error: {0}")]
    UngatedMlp(#[from] UngatedMlpNewError<B>),
    #[error("Unsupported attention head width: {0}, expected a multiple of 4")]
    UnsupportedHeadDim(u32),
}

#[derive(Debug, Error)]
pub enum VisionLayerEncodeError<B: Backend> {
    #[error("Attention error: {0}")]
    Attention(#[from] MixerEncodeError<B>),
    #[error("Backend error: {0}")]
    Backend(#[source] B::Error),
    #[error("MLP error: {0}")]
    Mlp(#[from] MlpEncodeError<B>),
}

pub struct VisionLayer<B: Backend> {
    pre_attention_norm: Normalization<B>,
    attention: Attention<B>,
    attention_scale: Option<LayerScale<B>>,
    pre_mlp_norm: Normalization<B>,
    mlp: UngatedMlp<B>,
    mlp_scale: Option<LayerScale<B>>,
    residual_add: <B::Kernels as Kernels<B>>::TensorAddScaleKernel,
    model_dim: u32,
}

impl<B: Backend> VisionLayer<B> {
    pub async fn new(
        data_type: DataType,
        config: &VisionLayerConfig,
        rope_config: &VisionRoPEConfig,
        class_rows: u32,
        parameter_tree: &ParameterTree<'_, B>,
        model_dim: u32,
        hidden_dim: u32,
        context: &B::Context,
    ) -> Result<Self, VisionLayerNewError<B>> {
        let head_dim = config.attention_config.head_dim;
        let rope_dim = rope_config.head_dim;
        if rope_dim == 0 || !rope_dim.is_multiple_of(4) || rope_dim > head_dim {
            return Err(VisionLayerNewError::InvalidRoPEDimension {
                rope_dim,
                head_dim,
            });
        }

        // The head padding kernels copy 4 consecutive channels per thread
        if !head_dim.is_multiple_of(4) {
            return Err(VisionLayerNewError::UnsupportedHeadDim(head_dim));
        }

        let padded_head_dim = head_dim.next_power_of_two().max(64);
        let attention = Self::load_padded_attention(
            data_type,
            &config.attention_config,
            rope_config,
            class_rows,
            &parameter_tree.subtree("attention"),
            model_dim,
            padded_head_dim,
            context,
        )
        .await?;

        let pre_attention_norm = Normalization::new(
            model_dim,
            data_type,
            data_type,
            None,
            ShortcutMode::None,
            &config.pre_attention_norm_config,
            &parameter_tree.subtree("pre_attention_norm"),
            context,
        )
        .await?;

        let pre_mlp_norm = Normalization::new(
            model_dim,
            data_type,
            data_type,
            None,
            ShortcutMode::None,
            &config.pre_mlp_norm_config,
            &parameter_tree.subtree("pre_mlp_norm"),
            context,
        )
        .await?;

        let mlp = UngatedMlp::new(
            data_type,
            &config.mlp_config,
            &parameter_tree.subtree("mlp"),
            model_dim,
            hidden_dim,
            model_dim,
            context,
        )
        .await?;

        let (attention_scale, mlp_scale) = if config.has_layer_scale {
            let attention_scale =
                LayerScale::new(data_type, "attention_scale", model_dim, parameter_tree, context).await?;
            let mlp_scale = LayerScale::new(data_type, "mlp_scale", model_dim, parameter_tree, context).await?;
            (Some(attention_scale), Some(mlp_scale))
        } else {
            (None, None)
        };

        let residual_add = <B::Kernels as Kernels<B>>::TensorAddScaleKernel::new(context, data_type, true, true)
            .map_err(VisionLayerNewError::Backend)?;

        Ok(Self {
            pre_attention_norm,
            attention,
            attention_scale,
            pre_mlp_norm,
            mlp,
            mlp_scale,
            residual_add,
            model_dim,
        })
    }

    pub fn encode(
        &self,
        mut stream: B::ScratchBuffer,
        batch_dim: &BatchTopology<B>,
        command_buffer: &mut Encoder<B>,
    ) -> Result<B::ScratchBuffer, VisionLayerEncodeError<B>> {
        let command_buffer = &mut *command_buffer.debug_group("vision layer");
        let row_count = batch_dim.size();
        let linear_rows = linear_rows_count(row_count);
        let elements = row_count * self.model_dim;

        let hidden = self
            .pre_attention_norm
            .encode(&stream, 0, linear_rows, None::<&mut B::ScratchBuffer>, command_buffer)
            .map_err(VisionLayerEncodeError::Backend)?;

        let mut attention = self.attention.encode(SublayerInput::Single(hidden), batch_dim, None, command_buffer)?;
        if let Some(attention_scale) = &self.attention_scale {
            attention = attention_scale
                .encode(&attention, row_count, command_buffer)
                .map_err(VisionLayerEncodeError::Backend)?;
        }

        self.residual_add.encode(
            None::<&B::ScratchBuffer>,
            Some(&attention),
            &mut stream,
            elements,
            elements,
            1.0,
            command_buffer,
        );

        let hidden = self
            .pre_mlp_norm
            .encode(&stream, 0, linear_rows, None::<&mut B::ScratchBuffer>, command_buffer)
            .map_err(VisionLayerEncodeError::Backend)?;

        let mut mlp = self.mlp.encode(hidden, linear_rows, command_buffer)?;
        if let Some(mlp_scale) = &self.mlp_scale {
            mlp = mlp_scale.encode(&mlp, row_count, command_buffer).map_err(VisionLayerEncodeError::Backend)?;
        }

        self.residual_add.encode(
            None::<&B::ScratchBuffer>,
            Some(&mlp),
            &mut stream,
            elements,
            elements,
            1.0,
            command_buffer,
        );

        Ok(stream)
    }

    async fn load_padded_attention(
        data_type: DataType,
        config: &AttentionConfig,
        rope_config: &VisionRoPEConfig,
        class_rows: u32,
        tree: &ParameterTree<'_, B>,
        model_dim: u32,
        padded_head_dim: u32,
        context: &B::Context,
    ) -> Result<Attention<B>, VisionLayerNewError<B>> {
        let qkv_heads_count = config.qkvg_head_count();
        let projection = <dyn Linear<B>>::new(
            model_dim,
            qkv_heads_count * config.head_dim,
            data_type,
            config.has_qkvg_biases,
            &tree.subtree("qkvg_projection"),
            context,
        )
        .await?;
        let projection = HeadPaddedLinear::new(
            projection,
            qkv_heads_count,
            config.head_dim,
            padded_head_dim,
            PaddedSide::Output,
            data_type,
            context,
        )
        .map_err(VisionLayerNewError::Backend)?;

        let out_proj = <dyn Linear<B>>::new(
            config.num_heads * config.head_dim,
            model_dim,
            data_type,
            config.has_out_biases,
            &tree.subtree("out_projection"),
            context,
        )
        .await?;
        let out_proj = HeadPaddedLinear::new(
            out_proj,
            config.num_heads,
            config.head_dim,
            padded_head_dim,
            PaddedSide::Input,
            data_type,
            context,
        )
        .map_err(VisionLayerNewError::Backend)?;

        let mut padded_config = config.clone();
        padded_config.head_dim = padded_head_dim;
        padded_config.scale = Some(config.scale.unwrap_or(1.0 / (config.head_dim as f32).sqrt()));

        let rope = create_vision_rope(rope_config, class_rows, context).map_err(VisionLayerNewError::Backend)?;
        let attention = Attention::with_projections(
            data_type,
            Some(rope),
            &padded_config,
            Box::new(projection),
            Box::new(out_proj),
            tree,
            context,
        )
        .await?;

        Ok(attention)
    }
}

fn create_vision_rope<B: Backend>(
    rope_config: &VisionRoPEConfig,
    class_rows: u32,
    context: &B::Context,
) -> Result<RoPE<B>, B::Error> {
    let half_dim = rope_config.head_dim / 2;
    let frequency_count = rope_config.head_dim / 4;
    // inv_freq = 1 / base ^ (arange(0, half_dim, 2) / half_dim)
    let inverse_frequencies: Vec<f32> = (0..half_dim)
        .map(|pair| 1.0 / rope_config.base.powf((2 * (pair % frequency_count)) as f32 / half_dim as f32))
        .collect();
    Ok(RoPE {
        // One half of the pairs rotates by the patch row, the other by its column
        axes: RoPEAxes::ContiguousGrid {
            height_pairs: frequency_count,
            width_pairs: frequency_count,
            width_first: matches!(rope_config.axis_order, AxisOrder::WidthHeight),
            adjacent_pairs: rope_config.interleaved,
            class_rows,
            position_offset: rope_config.position_offset,
        },
        ..RoPE::from_inverse_frequencies(&inverse_frequencies, 1.0, rope_config.head_dim, u32::MAX, context)?
    })
}
