use thiserror::Error;

use crate::{
    backends::{
        Backend,
        common::{BufferMut, BufferRef, CommandBufferEncoding, Kernels, kernel::TensorAddScaleKernel},
    },
    config::{
        token_mixer::attention::AttentionConfig,
        vision::encoder::{VisionLayerConfig, VisionRoPEConfig},
    },
    data_type::DataType,
    encodable_block::{
        batch_topology::BatchTopology,
        cell_grid::CellGrid,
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
        vision::head_padding::{HeadPaddedLinear, PaddedSide, linear_rows_count},
    },
    safetensors::ParameterTree,
    utils::size_for_shape::size_for_shape,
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
    pre_mlp_norm: Normalization<B>,
    mlp: UngatedMlp<B>,
    residual_add: <B::Kernels as Kernels<B>>::TensorAddScaleKernel,
    data_type: DataType,
    model_dim: u32,
    pub is_window_layer: bool,
}

impl<B: Backend> VisionLayer<B> {
    pub async fn new(
        data_type: DataType,
        config: &VisionLayerConfig,
        rope_config: &VisionRoPEConfig,
        class_rows: u32,
        is_window_layer: bool,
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

        let residual_add = <B::Kernels as Kernels<B>>::TensorAddScaleKernel::new(context, data_type, true, true)
            .map_err(VisionLayerNewError::Backend)?;

        Ok(Self {
            pre_attention_norm,
            attention,
            pre_mlp_norm,
            mlp,
            residual_add,
            data_type,
            model_dim,
            is_window_layer,
        })
    }

    pub fn encode(
        &self,
        mut stream: B::ScratchBuffer,
        batch_dim: &BatchTopology<B>,
        windows: Option<&[CellGrid]>,
        command_buffer: &mut B::Encoder,
    ) -> Result<B::ScratchBuffer, VisionLayerEncodeError<B>> {
        let command_buffer = &mut *command_buffer.debug_group("vision layer");
        let row_count = batch_dim.size();
        let linear_rows = linear_rows_count(row_count);
        let elements = row_count * self.model_dim;

        let hidden = self
            .pre_attention_norm
            .encode(&stream, 0, linear_rows, None, None, command_buffer)
            .map_err(VisionLayerEncodeError::Backend)?;

        let attention = match windows.filter(|_| self.is_window_layer) {
            Some(windows) => self.attend_windows(&hidden, windows, command_buffer)?,
            None => self.attention.encode(SublayerInput::Single(hidden), batch_dim, None, command_buffer)?,
        };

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
            .encode(&stream, 0, linear_rows, None, None, command_buffer)
            .map_err(VisionLayerEncodeError::Backend)?;

        let mlp = self.mlp.encode(hidden, linear_rows, command_buffer)?;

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

    /// Runs attention over each window as over a separate image.
    fn attend_windows(
        &self,
        hidden: &B::ScratchBuffer,
        windows: &[CellGrid],
        command_buffer: &mut B::Encoder,
    ) -> Result<B::ScratchBuffer, VisionLayerEncodeError<B>> {
        let row_size = size_for_shape(&[self.model_dim], self.data_type);
        let row_count = windows.iter().map(|window| window.cell_count()).sum::<u32>();
        let mut output = command_buffer
            .allocate_scratch_for_shape(&[row_count, self.model_dim], self.data_type)
            .map_err(VisionLayerEncodeError::Backend)?;

        let mut start = 0;
        for &window in windows {
            let window_rows = window.cell_count();
            let linear_rows = linear_rows_count(window_rows);
            let window_size = window_rows as usize * row_size;
            let mut window_hidden = command_buffer
                .allocate_scratch_for_shape(&[linear_rows, self.model_dim], self.data_type)
                .map_err(VisionLayerEncodeError::Backend)?;

            let hidden_src = hidden.subrange(start..start + window_size);
            let hidden_dst = window_hidden.subrange_mut(..window_size);
            command_buffer.encode_copy(hidden_src, hidden_dst);
            if linear_rows > window_rows {
                command_buffer.encode_fill(window_hidden.subrange_mut(window_size..), 0);
            }

            let attention = self.attention.encode(
                SublayerInput::Single(window_hidden),
                &BatchTopology::image(window, 0..window_rows),
                None,
                command_buffer,
            )?;
            let attn_src = attention.subrange(..window_size);
            let attn_dst = output.subrange_mut(start..start + window_size);
            command_buffer.encode_copy(attn_src, attn_dst);

            start += window_size;
        }
        Ok(output)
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
        // Split halves, height first: the first half of the pairs rotates by the patch row, the second by its column
        axes: RoPEAxes::ContiguousGrid {
            height_pairs: frequency_count,
            width_pairs: frequency_count,
            class_rows,
            position_offset: rope_config.position_offset,
        },
        ..RoPE::from_inverse_frequencies(&inverse_frequencies, 1.0, rope_config.head_dim, u32::MAX, context)?
    })
}

#[cfg(test)]
#[path = "../../../unit/encodable_block/vision/layer_test.rs"]
mod tests;
