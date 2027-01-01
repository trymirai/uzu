use shoji::types::session::vision::VisionImage;
use thiserror::Error;

use crate::{
    backends::{
        Backend,
        common::{
            Buffer, BufferMut, BufferRef, CommandBufferEncoding, Context, CpuBuffer, GlobalBufferCpuGpu, GpuBuffer,
            Kernels,
            gpu_types::vision::{AlphaBackground, ENCODER_IMAGE_CHANNELS, PixelLayout},
            kernel::{
                VisionGatherRowsKernel, VisionImagePreprocessKernel, VisionPatchifyKernel,
                vision_resize::{ResizeFilter, ResizeTable},
            },
        },
    },
    config::vision::{
        VisionConfig,
        preprocessing::{AnyImageAlphaBackgroundConfig, AnyImageSizeConfig, RgbColor},
    },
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
            projection::{VisionProjection, VisionProjectionEncodeError, VisionProjectionNewError},
            window::WindowPartition,
        },
    },
    safetensors::{ParameterLoaderError, ParameterTree},
    utils::size_for_shape::size_for_shape,
};

#[derive(Debug, Error)]
pub enum VisionLoadError<B: Backend> {
    #[error("Backend error: {0}")]
    Backend(#[source] B::Error),
    #[error("Attention window size {window_size} must be a positive multiple of the spatial merge size {merge_size}")]
    InvalidWindowSize {
        window_size: u32,
        merge_size: u32,
    },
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
    #[error("Parameter loading error: {0}")]
    Parameter(#[from] ParameterLoaderError<B>),
    #[error("Position embedding error: {0}")]
    PositionEmbedding(#[from] VisionPositionEmbeddingNewError<B>),
    #[error("Projection error: {0}")]
    Projection(#[from] VisionProjectionNewError<B>),
    #[error("MLP error: {0}")]
    UngatedMlp(#[from] UngatedMlpNewError<B>),
    #[error("Unsupported data type: {0:?}")]
    UnsupportedDataType(DataType),
    #[error("Unsupported input channel count: {0}, expected RGB")]
    UnsupportedInChannels(u32),
    #[error("Unsupported image padding value: {0}, expected -1")]
    UnsupportedPaddingValue(f32),
    #[error("Window attention doesn't support class tokens")]
    UnsupportedWindowClassToken,
    #[error("Window attention layer {layer_index} is out of range, the encoder has {layer_count} layers")]
    WindowLayerOutOfRange {
        layer_index: u32,
        layer_count: usize,
    },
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
    #[error("Load error: {0}")]
    Load(#[from] VisionLoadError<B>),
    #[error("MLP error: {0}")]
    Mlp(#[from] MlpEncodeError<B>),
    #[error("Model has no vision encoder")]
    NoVisionEncoder,
    #[error("Projection error: {0}")]
    Projection(#[from] VisionProjectionEncodeError<B>),
}

pub struct VisionEncodedImage<B: Backend> {
    pub embeddings: B::GlobalGpuBuffer,
    pub grid: CellGrid,
}

pub struct VisionModel<B: Backend> {
    pub config: VisionConfig,
    data_type: DataType,
    alpha_background: AlphaBackground,
    pad_pixels: bool,
    resize_filter: ResizeFilter,
    image_mean: B::GlobalGpuBuffer,
    image_std: B::GlobalGpuBuffer,
    image_preprocess_rgb: <B::Kernels as Kernels<B>>::VisionImagePreprocessKernel,
    image_preprocess_rgba: <B::Kernels as Kernels<B>>::VisionImagePreprocessKernel,
    patchify: <B::Kernels as Kernels<B>>::VisionPatchifyKernel,
    patch_emb: Box<dyn Linear<B>>,
    pos_emb: VisionPositionEmbedding<B>,
    cls_emb: Option<B::GlobalGpuBuffer>,
    pre_encoder_norm: Option<Normalization<B>>,
    layers: Box<[VisionLayer<B>]>,
    gather_rows: <B::Kernels as Kernels<B>>::VisionGatherRowsKernel,
    merger_norm: Option<Normalization<B>>,
    merger_mlp: UngatedMlp<B>,
    projection: Option<VisionProjection<B>>,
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

        let layer_count = config.encoder_config.layer_configs.len();
        if let Some(window_config) = &config.encoder_config.window_config {
            let window_size = window_config.size_in_patches;
            let merge_size = config.encoder_config.spatial_merge_size;
            if window_size == 0 || !window_size.is_multiple_of(merge_size) {
                return Err(VisionLoadError::InvalidWindowSize {
                    window_size,
                    merge_size,
                });
            }
            if config.encoder_config.has_class_token {
                return Err(VisionLoadError::UnsupportedWindowClassToken);
            }
            if let Some(&layer_index) =
                window_config.layer_indices.iter().find(|&&layer_index| layer_index as usize >= layer_count)
            {
                return Err(VisionLoadError::WindowLayerOutOfRange {
                    layer_index,
                    layer_count,
                });
            }
        }

        let alpha_background = match &config.preprocessing_config.alpha_background_config {
            AnyImageAlphaBackgroundConfig::ImageSolidBackgroundConfig(config) => AlphaBackground {
                cell_size: 0,
                light: rgb_channels(&config.color),
                dark: rgb_channels(&config.color),
            },
            AnyImageAlphaBackgroundConfig::ImageCheckerboardBackgroundConfig(config) => AlphaBackground {
                cell_size: config.cell_size,
                light: rgb_channels(&config.light),
                dark: rgb_channels(&config.dark),
            },
        };

        let pad_pixels = match &config.preprocessing_config.image_size_config {
            AnyImageSizeConfig::ImageResizeConfig(_) => false,
            // The patchify kernels pad with -1 only
            AnyImageSizeConfig::ImageResizePaddingConfig(config) if config.padding_value == -1.0 => true,
            AnyImageSizeConfig::ImageResizePaddingConfig(config) => {
                return Err(VisionLoadError::UnsupportedPaddingValue(config.padding_value));
            },
            AnyImageSizeConfig::ImageResizeToTokenBudgetConfig(_) => false,
        };
        let resize_filter = match &config.preprocessing_config.image_size_config {
            AnyImageSizeConfig::ImageResizeToTokenBudgetConfig(_) => ResizeFilter::Lanczos3,
            AnyImageSizeConfig::ImageResizeConfig(_) | AnyImageSizeConfig::ImageResizePaddingConfig(_) => {
                ResizeFilter::CatmullRom
            },
        };

        let solid_background = alpha_background.cell_size == 0;
        let image_preprocess_rgb =
            <B::Kernels as Kernels<B>>::VisionImagePreprocessKernel::new(context, PixelLayout::RGB, solid_background)
                .map_err(VisionLoadError::Backend)?;
        let image_preprocess_rgba =
            <B::Kernels as Kernels<B>>::VisionImagePreprocessKernel::new(context, PixelLayout::RGBA, solid_background)
                .map_err(VisionLoadError::Backend)?;

        let patchify = <B::Kernels as Kernels<B>>::VisionPatchifyKernel::new(context, data_type, pad_pixels)
            .map_err(VisionLoadError::Backend)?;

        let patch_dim = config.encoder_config.in_channels
            * config.encoder_config.temporal_patch_size
            * config.encoder_config.patch_size.pow(2);
        let model_dim = config.encoder_config.model_dim;
        let patch_emb = <dyn Linear<B>>::new(
            patch_dim,
            model_dim,
            data_type,
            config.encoder_config.has_patch_embedding_biases,
            &parameter_tree.subtree("patch_embedding"),
            context,
        )
        .await?;

        let pos_emb = VisionPositionEmbedding::new(
            data_type,
            &config.encoder_config.position_embedding_config,
            model_dim,
            &parameter_tree.subtree("position_embedding"),
            context,
        )
        .await?;

        let cls_emb = if config.encoder_config.has_class_token {
            Some(parameter_tree.read_buffer("class_embedding", &[model_dim], data_type).await?)
        } else {
            None
        };

        let pre_encoder_norm = if let Some(pre_encoder_norm_config) = &config.encoder_config.pre_encoder_norm_config {
            let normalization = Normalization::new(
                model_dim,
                data_type,
                data_type,
                None,
                ShortcutMode::None,
                pre_encoder_norm_config,
                &parameter_tree.subtree("pre_encoder_norm"),
                context,
            )
            .await?;
            Some(normalization)
        } else {
            None
        };

        let mut layers = Vec::with_capacity(config.encoder_config.layer_configs.len());
        for (index, layer_config) in config.encoder_config.layer_configs.iter().enumerate() {
            let layer_tree = parameter_tree.subtree(&format!("layers.{index}"));
            let vision_layer = VisionLayer::new(
                data_type,
                layer_config,
                &config.encoder_config.rope_config,
                u32::from(config.encoder_config.has_class_token),
                &layer_tree,
                model_dim,
                config.encoder_config.hidden_dim,
                context,
            )
            .await?;
            layers.push(vision_layer);
        }

        let gather_rows = <B::Kernels as Kernels<B>>::VisionGatherRowsKernel::new(context, data_type)
            .map_err(VisionLoadError::Backend)?;

        let merger_norm = if let Some(merger_norm_config) = &config.encoder_config.merger_norm_config {
            let normalization = Normalization::new(
                model_dim,
                data_type,
                data_type,
                None,
                ShortcutMode::None,
                merger_norm_config,
                &parameter_tree.subtree("merger_norm"),
                context,
            )
            .await?;
            Some(normalization)
        } else {
            None
        };

        let merged_dim = model_dim * config.encoder_config.spatial_merge_size.pow(2);
        let (merger_hidden_dim, merger_output_dim) = match &config.encoder_config.projection_config {
            Some(projection_config) => (projection_config.input_dim, projection_config.input_dim),
            None => (merged_dim, config.encoder_config.output_dim),
        };
        let merger_mlp = UngatedMlp::new(
            data_type,
            &config.encoder_config.merger_mlp_config,
            &parameter_tree.subtree("merger_mlp"),
            merged_dim,
            merger_hidden_dim,
            merger_output_dim,
            context,
        )
        .await?;

        let projection = if let Some(projection_config) = &config.encoder_config.projection_config {
            let projection = VisionProjection::new(
                data_type,
                projection_config,
                // The projection config has no activation of its own: as in lalamo, it reuses the merger's
                &config.encoder_config.merger_mlp_config.activation,
                &parameter_tree.subtree("projection"),
                config.encoder_config.output_dim,
                context,
            )
            .await?;
            Some(projection)
        } else {
            None
        };

        let image_mean =
            channel_buffer::<B>(context, &config.preprocessing_config.image_mean).map_err(VisionLoadError::Backend)?;
        let image_std =
            channel_buffer::<B>(context, &config.preprocessing_config.image_std).map_err(VisionLoadError::Backend)?;

        Ok(Self {
            config,
            data_type,
            alpha_background,
            pad_pixels,
            resize_filter,
            image_mean,
            image_std,
            image_preprocess_rgb,
            image_preprocess_rgba,
            patchify,
            patch_emb,
            pos_emb,
            cls_emb,
            pre_encoder_norm,
            layers: layers.into(),
            gather_rows,
            merger_norm,
            merger_mlp,
            projection,
        })
    }

    pub fn encode(
        &self,
        image: &VisionImage,
        command_buffer: &mut B::Encoder,
    ) -> Result<VisionEncodedImage<B>, VisionEncodeError<B>> {
        let command_buffer = &mut *command_buffer.debug_group("vision encode");

        // preprocess
        let grid = self.config.patch_grid(image)?;
        let patch_size = self.config.encoder_config.patch_size;
        let (width, height) = if self.pad_pixels {
            (image.width, image.height)
        } else {
            (grid.width * patch_size, grid.height * patch_size)
        };
        let source = command_buffer.allocate_constant_from_slice(&image.pixels).map_err(VisionEncodeError::Backend)?;
        // Preprocessing keeps the pixels of an RGB image of the target size as they are
        let is_preprocessed =
            pixel_layout(image.layout) == PixelLayout::RGB && (image.width, image.height) == (width, height);
        let preprocessed;
        let pixels: &dyn GpuBuffer<B> = if is_preprocessed {
            &source
        } else {
            preprocessed = self.preprocess(&source, image, width, height, command_buffer)?;
            &preprocessed
        };

        // patchify
        let patch_rows = grid.cell_count();
        let class_rows = u32::from(self.cls_emb.is_some());
        let encoder_rows = class_rows + patch_rows;
        let linear_rows = linear_rows_count(encoder_rows);
        let patch_dim = self.config.encoder_config.in_channels
            * self.config.encoder_config.temporal_patch_size
            * patch_size
            * patch_size;
        let mut patches = command_buffer
            .allocate_scratch_for_shape(&[linear_rows, patch_dim], self.data_type)
            .map_err(VisionEncodeError::Backend)?;
        command_buffer.encode_fill(&mut patches, 0);
        self.patchify.encode(
            pixels,
            width,
            height,
            &mut patches,
            patch_rows,
            &self.image_mean,
            &self.image_std,
            patch_size,
            grid.merge_size,
            self.config.encoder_config.temporal_patch_size,
            command_buffer,
        );

        // embeddings
        let mut stream = self.patch_emb.encode(patches, linear_rows, command_buffer)?;
        self.pos_emb.encode(&mut stream, grid, command_buffer).map_err(VisionEncodeError::Backend)?;
        if let Some(cls_emb) = &self.cls_emb {
            stream = self.prepend_class_token(cls_emb, &stream, linear_rows, command_buffer)?;
        }

        // pre-encoder norm
        if let Some(pre_encoder_norm) = &self.pre_encoder_norm {
            stream = pre_encoder_norm
                .encode(&stream, 0, linear_rows, None, None, command_buffer)
                .map_err(VisionEncodeError::Backend)?;
        }

        // layers
        let batch_dim = BatchTopology::image(grid, 0..encoder_rows);

        let window_config = self.config.encoder_config.window_config.as_ref();
        let partition = window_config
            .map(|window_config| WindowPartition::new(grid, window_config.size_in_patches))
            .filter(|partition| partition.windows.len() > 1);
        let windows = partition.as_ref().map(|partition| &*partition.windows);

        let mut is_prev_layer_window = false;
        for (index, layer) in self.layers.iter().enumerate() {
            let is_window_layer =
                window_config.is_some_and(|window_config| window_config.layer_indices.contains(&(index as u32)));

            // Window layers need the patches of each window together, full attention layers need the grid order
            if let Some(partition) = &partition
                && is_window_layer != is_prev_layer_window
            {
                let row_indices = if is_window_layer {
                    &partition.order
                } else {
                    &partition.inverse
                };
                stream = self.reorder_patches(&stream, row_indices, linear_rows, command_buffer)?;
                is_prev_layer_window = is_window_layer;
            }

            let layer_windows = if is_window_layer {
                windows
            } else {
                None
            };
            stream = layer.encode(stream, &batch_dim, layer_windows, command_buffer)?;
        }
        if let Some(partition) = &partition
            && is_prev_layer_window
        {
            stream = self.reorder_patches(&stream, &partition.inverse, linear_rows, command_buffer)?;
        }

        // merger
        if let Some(merger_norm) = &self.merger_norm {
            stream = merger_norm
                .encode(&stream, class_rows, patch_rows, None, None, command_buffer)
                .map_err(VisionEncodeError::Backend)?;
        } else if class_rows > 0 {
            stream = self.remove_class_token(&stream, patch_rows, command_buffer)?;
        }
        let token_grid = grid.merged();
        let mut embeddings = self.merger_mlp.encode(stream, token_grid.cell_count(), command_buffer)?;

        if let Some(projection) = &self.projection {
            embeddings = projection.encode(embeddings, token_grid.cell_count(), command_buffer)?;
        }

        // Outlives the scratch memory of the encoder
        let mut output =
            command_buffer.context().create_buffer_gpu(embeddings.size()).map_err(VisionEncodeError::Backend)?;
        command_buffer.encode_copy(&embeddings, &mut output);

        Ok(VisionEncodedImage {
            embeddings: output,
            grid: token_grid,
        })
    }

    fn preprocess(
        &self,
        source: impl BufferRef<B>,
        image: &VisionImage,
        width: u32,
        height: u32,
        command_buffer: &mut B::Encoder,
    ) -> Result<B::ScratchBuffer, VisionEncodeError<B>> {
        let mut pixels = command_buffer
            .allocate_scratch((width * height * ENCODER_IMAGE_CHANNELS) as usize)
            .map_err(VisionEncodeError::Backend)?;

        let x_table = ResizeTable::new(self.resize_filter, image.width, width);
        let y_table = ResizeTable::new(self.resize_filter, image.height, height);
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
            source,
            image.width,
            image.height,
            &mut pixels,
            width,
            height,
            self.alpha_background,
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

    /// Row `i` of the result is row `row_indices[i]` of `stream`
    fn reorder_patches(
        &self,
        stream: &B::ScratchBuffer,
        row_indices: &[u32],
        linear_rows: u32,
        command_buffer: &mut B::Encoder,
    ) -> Result<B::ScratchBuffer, VisionEncodeError<B>> {
        let model_dim = self.config.encoder_config.model_dim;
        let row_count = row_indices.len() as u32;
        let row_indices =
            command_buffer.allocate_constant_from_slice(row_indices).map_err(VisionEncodeError::Backend)?;
        let mut output = command_buffer
            .allocate_scratch_for_shape(&[linear_rows, model_dim], self.data_type)
            .map_err(VisionEncodeError::Backend)?;
        if linear_rows > row_count {
            let patches_size = size_for_shape(&[row_count, model_dim], self.data_type);
            command_buffer.encode_fill(output.subrange_mut(patches_size..), 0);
        }
        self.gather_rows.encode(stream, &row_indices, &mut output, model_dim, row_count, command_buffer);
        Ok(output)
    }

    fn prepend_class_token(
        &self,
        cls_emb: &B::GlobalGpuBuffer,
        stream: &B::ScratchBuffer,
        linear_rows: u32,
        command_buffer: &mut B::Encoder,
    ) -> Result<B::ScratchBuffer, VisionEncodeError<B>> {
        let model_dim = self.config.encoder_config.model_dim;
        let row_size = size_for_shape(&[model_dim], self.data_type);
        let patches_size = size_for_shape(&[linear_rows - 1, model_dim], self.data_type);
        let mut output = command_buffer
            .allocate_scratch_for_shape(&[linear_rows, model_dim], self.data_type)
            .map_err(VisionEncodeError::Backend)?;
        command_buffer.encode_copy(cls_emb, output.subrange_mut(..row_size));
        command_buffer.encode_copy(stream.subrange(..patches_size), output.subrange_mut(row_size..));
        Ok(output)
    }

    fn remove_class_token(
        &self,
        stream: &B::ScratchBuffer,
        patch_rows: u32,
        command_buffer: &mut B::Encoder,
    ) -> Result<B::ScratchBuffer, VisionEncodeError<B>> {
        let model_dim = self.config.encoder_config.model_dim;
        let row_size = size_for_shape(&[model_dim], self.data_type);
        let patches_size = size_for_shape(&[patch_rows, model_dim], self.data_type);
        let mut patches = command_buffer
            .allocate_scratch_for_shape(&[patch_rows, model_dim], self.data_type)
            .map_err(VisionEncodeError::Backend)?;
        command_buffer.encode_copy(stream.subrange(row_size..row_size + patches_size), &mut patches);
        Ok(patches)
    }
}

impl VisionConfig {
    pub fn image_token_count(
        &self,
        image: &VisionImage,
    ) -> Result<usize, VisionImageError> {
        Ok(self.patch_grid(image)?.merged().cell_count() as usize)
    }

    fn patch_grid(
        &self,
        image: &VisionImage,
    ) -> Result<CellGrid, VisionImageError> {
        let config = &self.encoder_config;
        patch_grid(
            image,
            config.patch_size,
            config.spatial_merge_size,
            config.temporal_patch_size,
            config.model_dim,
            &self.preprocessing_config.image_size_config,
        )
    }
}

fn rgb_channels(color: &RgbColor) -> [u32; ENCODER_IMAGE_CHANNELS as usize] {
    [color.red, color.green, color.blue]
}

fn channel_buffer<B: Backend>(
    context: &B::Context,
    values: &[f32; ENCODER_IMAGE_CHANNELS as usize],
) -> Result<B::GlobalGpuBuffer, B::Error> {
    let mut buffer = context.create_buffer_cpu_gpu(size_of_val(values))?;
    buffer.copyin(values);
    buffer.handoff()
}
