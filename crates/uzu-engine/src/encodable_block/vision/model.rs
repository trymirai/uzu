use shoji::types::session::vision::VisionImage;
use thiserror::Error;

use crate::{
    backends::{
        Backend,
        common::{
            CommandBufferEncoding, Context, CpuBuffer, Encoder, GlobalBufferCpuGpu, Kernels,
            gpu_types::vision::{AlphaBackground, ENCODER_IMAGE_CHANNELS, PixelLayout},
            kernel::{VisionImagePreprocessKernel, VisionPatchifyKernel, vision_resize::ResizeTable},
        },
    },
    config::vision::VisionConfig,
    data_type::DataType,
    encodable_block::{
        batch_topology::BatchTopology,
        cell_grid::CellGrid,
        linear::{Linear, LinearBlockError, LinearEncodeError},
        mlp::{MlpEncodeError, UngatedMlp, UngatedMlpNewError},
        normalization::{Normalization, NormalizationNewError, ShortcutMode},
        vision::{
            head_padding::linear_rows_count,
            layer::{VisionLayer, VisionLayerEncodeError, VisionLayerNewError},
            patch_grid::{VisionImageError, patch_grid, pixel_layout},
            position_embedding::{VisionPositionEmbedding, VisionPositionEmbeddingNewError},
        },
    },
    safetensors::ParameterTree,
};

#[derive(Debug, Error)]
pub enum VisionLoadError<B: Backend> {
    #[error("Backend error: {0}")]
    Backend(#[source] B::Error),
    #[error("Vision layer error: {0}")]
    Layer(#[from] VisionLayerNewError<B>),
    #[error("Linear block error: {0}")]
    Linear(#[from] LinearBlockError<B>),
    #[error("Normalization error: {0}")]
    Normalization(#[from] NormalizationNewError<B>),
    #[error("Vision output dim {output_dim} doesn't match decoder model dim {decoder_model_dim}")]
    OutputDimMismatch {
        output_dim: u32,
        decoder_model_dim: u32,
    },
    #[error("Position embedding error: {0}")]
    PositionEmbedding(#[from] VisionPositionEmbeddingNewError<B>),
    #[error("MLP error: {0}")]
    UngatedMlp(#[from] UngatedMlpNewError<B>),
    #[error("Unsupported data type: {0:?}")]
    UnsupportedDataType(DataType),
    #[error("Unsupported input channel count: {0}, expected RGB")]
    UnsupportedInChannels(u32),
}

#[derive(Debug, Error)]
pub enum VisionEncodeError<B: Backend> {
    #[error("Backend error: {0}")]
    Backend(#[source] B::Error),
    #[error("Image error: {0}")]
    Image(#[from] VisionImageError),
    #[error("Input ends with an image, but generation continues from a token")]
    ImageAtEnd,
    #[error("Vision layer error: {0}")]
    Layer(#[from] VisionLayerEncodeError<B>),
    #[error("Linear error: {0}")]
    Linear(#[from] LinearEncodeError<B>),
    #[error("MLP error: {0}")]
    Mlp(#[from] MlpEncodeError<B>),
    #[error("Model has no vision encoder")]
    NoVisionEncoder,
}

pub struct VisionEncodedImage<B: Backend> {
    pub embeddings: B::ScratchBuffer,
    pub grid: CellGrid,
}

/// Background behind transparent pixels: the default configuration for qwen models, other models could use other values
const ALPHA_BACKGROUND: AlphaBackground = AlphaBackground {
    cell_size: 0,
    light: [u8::MAX as u32; 3],
    dark: [u8::MAX as u32; 3],
};

pub struct VisionModel<B: Backend> {
    pub config: VisionConfig,
    data_type: DataType,
    image_mean: B::GlobalGpuBuffer,
    image_std: B::GlobalGpuBuffer,
    image_preprocess_rgb: <B::Kernels as Kernels<B>>::VisionImagePreprocessKernel,
    image_preprocess_rgba: <B::Kernels as Kernels<B>>::VisionImagePreprocessKernel,
    patchify: <B::Kernels as Kernels<B>>::VisionPatchifyKernel,
    patch_emb: Box<dyn Linear<B>>,
    pos_emb: VisionPositionEmbedding<B>,
    layers: Box<[VisionLayer<B>]>,
    merger_norm: Normalization<B>,
    merger_mlp: UngatedMlp<B>,
}

impl<B: Backend> VisionModel<B> {
    pub async fn new(
        data_type: DataType,
        config: VisionConfig,
        parameter_tree: &ParameterTree<'_, B>,
        decoder_model_dim: u32,
        context: &B::Context,
    ) -> Result<Self, VisionLoadError<B>> {
        if data_type != DataType::BF16 {
            return Err(VisionLoadError::UnsupportedDataType(data_type));
        };

        // The patchify kernels take RGB pixels
        if config.encoder_config.in_channels != ENCODER_IMAGE_CHANNELS {
            return Err(VisionLoadError::UnsupportedInChannels(config.encoder_config.in_channels));
        }

        // Image embeddings replace decoder token embeddings row by row
        if config.encoder_config.output_dim != decoder_model_dim {
            return Err(VisionLoadError::OutputDimMismatch {
                output_dim: config.encoder_config.output_dim,
                decoder_model_dim,
            });
        }

        let solid_background = ALPHA_BACKGROUND.cell_size == 0;
        let image_preprocess_rgb =
            <B::Kernels as Kernels<B>>::VisionImagePreprocessKernel::new(context, PixelLayout::RGB, solid_background)
                .map_err(VisionLoadError::Backend)?;
        let image_preprocess_rgba =
            <B::Kernels as Kernels<B>>::VisionImagePreprocessKernel::new(context, PixelLayout::RGBA, solid_background)
                .map_err(VisionLoadError::Backend)?;

        let patchify = <B::Kernels as Kernels<B>>::VisionPatchifyKernel::new(context, data_type)
            .map_err(VisionLoadError::Backend)?;

        let patch_dim = config.encoder_config.in_channels
            * config.encoder_config.temporal_patch_size
            * config.encoder_config.patch_size.pow(2);
        let model_dim = config.encoder_config.model_dim;
        let patch_emb = <dyn Linear<B>>::new(
            patch_dim,
            model_dim,
            data_type,
            true,
            &parameter_tree.subtree("patch_embedding"),
            context,
        )
        .await?;

        let num_positions = config.encoder_config.position_embedding_config.num_positions;
        let pos_emb = VisionPositionEmbedding::new(
            data_type,
            num_positions,
            model_dim,
            &parameter_tree.subtree("position_embedding"),
            context,
        )
        .await?;

        let mut layers = Vec::with_capacity(config.encoder_config.layer_configs.len());
        for (index, layer_config) in config.encoder_config.layer_configs.iter().enumerate() {
            let layer_tree = parameter_tree.subtree(&format!("layers.{index}"));
            let vision_layer = VisionLayer::new(
                data_type,
                layer_config,
                &config.encoder_config.rope_config,
                &layer_tree,
                model_dim,
                config.encoder_config.hidden_dim,
                context,
            )
            .await?;
            layers.push(vision_layer);
        }

        let merger_norm = Normalization::new(
            model_dim,
            data_type,
            data_type,
            None,
            ShortcutMode::None,
            &config.encoder_config.merger_norm_config,
            &parameter_tree.subtree("merger_norm"),
            context,
        )
        .await?;

        let merged_dim = model_dim * config.encoder_config.spatial_merge_size.pow(2);
        let merger_mlp = UngatedMlp::new(
            data_type,
            &config.encoder_config.merger_mlp_config,
            &parameter_tree.subtree("merger_mlp"),
            merged_dim,
            merged_dim,
            config.encoder_config.output_dim,
            context,
        )
        .await?;

        let image_mean =
            channel_buffer::<B>(context, &config.preprocessing_config.image_mean).map_err(VisionLoadError::Backend)?;
        let image_std =
            channel_buffer::<B>(context, &config.preprocessing_config.image_std).map_err(VisionLoadError::Backend)?;

        Ok(Self {
            config,
            data_type,
            image_mean,
            image_std,
            image_preprocess_rgb,
            image_preprocess_rgba,
            patchify,
            patch_emb,
            pos_emb,
            layers: layers.into(),
            merger_norm,
            merger_mlp,
        })
    }

    pub fn encode(
        &self,
        image: &VisionImage,
        command_buffer: &mut Encoder<B>,
    ) -> Result<VisionEncodedImage<B>, VisionEncodeError<B>> {
        let command_buffer = &mut *command_buffer.debug_group("vision encode");

        // preprocess
        let grid = self.patch_grid(image)?;
        let patch_size = self.config.encoder_config.patch_size;
        let width = grid.width * patch_size;
        let height = grid.height * patch_size;
        let pixels = self.preprocess(command_buffer, image, width, height)?;

        // patchify
        let rows = grid.cell_count();
        let linear_rows = linear_rows_count(rows);
        let patch_dim = self.config.encoder_config.in_channels
            * self.config.encoder_config.temporal_patch_size
            * patch_size
            * patch_size;
        let mut patches = command_buffer
            .allocate_scratch_for_shape(&[linear_rows, patch_dim], self.data_type)
            .map_err(VisionEncodeError::Backend)?;
        command_buffer.encode_fill(&mut patches, 0);
        self.patchify.encode(
            &pixels,
            &mut patches,
            &self.image_mean,
            &self.image_std,
            width,
            patch_size,
            grid.merge_size,
            self.config.encoder_config.temporal_patch_size,
            rows,
            command_buffer,
        );

        // embeddings
        let mut stream = self.patch_emb.encode(patches, linear_rows, command_buffer)?;
        self.pos_emb.encode(&mut stream, grid, command_buffer);

        // layers
        let batch_dim = BatchTopology::image(grid, 0..rows);
        for layer in self.layers.iter() {
            stream = layer.encode(stream, &batch_dim, command_buffer)?;
        }

        // merger
        let normalized = self
            .merger_norm
            .encode(&stream, 0, rows, None::<&mut B::ScratchBuffer>, command_buffer)
            .map_err(VisionEncodeError::Backend)?;
        let token_grid = grid.merged();
        let embeddings = self.merger_mlp.encode(normalized, token_grid.cell_count(), command_buffer)?;

        Ok(VisionEncodedImage {
            embeddings,
            grid: token_grid,
        })
    }

    pub fn image_token_count(
        &self,
        image: &VisionImage,
    ) -> Result<usize, VisionImageError> {
        Ok(self.patch_grid(image)?.merged().cell_count() as usize)
    }

    fn preprocess(
        &self,
        command_buffer: &mut Encoder<B>,
        image: &VisionImage,
        width: u32,
        height: u32,
    ) -> Result<B::ScratchBuffer, VisionEncodeError<B>> {
        let source = command_buffer.allocate_constant_from_slice(&image.pixels).map_err(VisionEncodeError::Backend)?;
        let mut pixels = command_buffer
            .allocate_scratch((width * height * ENCODER_IMAGE_CHANNELS) as usize)
            .map_err(VisionEncodeError::Backend)?;

        let x_table = ResizeTable::new(image.width, width);
        let y_table = ResizeTable::new(image.height, height);
        let x_windows =
            command_buffer.allocate_constant_from_slice(&x_table.windows).map_err(VisionEncodeError::Backend)?;
        let x_weights =
            command_buffer.allocate_constant_from_slice(&x_table.weights).map_err(VisionEncodeError::Backend)?;
        let y_windows =
            command_buffer.allocate_constant_from_slice(&y_table.windows).map_err(VisionEncodeError::Backend)?;
        let y_weights =
            command_buffer.allocate_constant_from_slice(&y_table.weights).map_err(VisionEncodeError::Backend)?;

        let image_preprocess = match pixel_layout(image.layout) {
            PixelLayout::RGB => &self.image_preprocess_rgb,
            PixelLayout::RGBA => &self.image_preprocess_rgba,
        };
        image_preprocess.encode(
            &source,
            image.width,
            image.height,
            &mut pixels,
            width,
            height,
            ALPHA_BACKGROUND,
            &x_windows,
            &x_weights,
            x_table.window_capacity,
            &y_windows,
            &y_weights,
            y_table.window_capacity,
            command_buffer,
        );

        Ok(pixels)
    }

    fn patch_grid(
        &self,
        image: &VisionImage,
    ) -> Result<CellGrid, VisionImageError> {
        let config = &self.config.encoder_config;
        let preprocessing_config = &self.config.preprocessing_config;
        patch_grid(
            image,
            config.patch_size,
            config.spatial_merge_size,
            config.temporal_patch_size,
            config.model_dim,
            preprocessing_config.min_pixels,
            preprocessing_config.max_pixels,
        )
    }
}

fn channel_buffer<B: Backend>(
    context: &B::Context,
    values: &[f32; ENCODER_IMAGE_CHANNELS as usize],
) -> Result<B::GlobalGpuBuffer, B::Error> {
    let mut buffer = context.create_buffer_cpu_gpu(size_of_val(values))?;
    buffer.copyin(values);
    buffer.handoff()
}
