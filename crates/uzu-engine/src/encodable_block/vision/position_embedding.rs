use thiserror::Error;

use crate::{
    backends::{
        Backend,
        common::{BufferMut, CommandBufferEncoding, Kernels, kernel::VisionPositionEmbeddingKernel},
    },
    config::vision::encoder::{
        VisionPositionEmbeddingConfig, VisionPositionEmbeddingGridOrder, VisionPositionEmbeddingPadding,
    },
    data_type::DataType,
    encodable_block::cell_grid::CellGrid,
    safetensors::{ParameterLoaderError, ParameterTree},
};

#[derive(Debug, Error)]
pub enum VisionPositionEmbeddingNewError<B: Backend> {
    #[error("Backend error: {0}")]
    Backend(#[source] B::Error),
    #[error("Position table size {0} isn't a square")]
    NonSquareTable(u32),
    #[error("Parameter loading error: {0}")]
    Parameter(#[from] ParameterLoaderError<B>),
    #[error("Model dim {0} isn't a multiple of 4")]
    UnsupportedModelDim(u32),
}

pub struct VisionPositionEmbedding<B: Backend> {
    table: B::GlobalGpuBuffer,
    side: u32,
    model_dim: u32,
    kernel: <B::Kernels as Kernels<B>>::VisionPositionEmbeddingKernel,
}

impl<B: Backend> VisionPositionEmbedding<B> {
    pub async fn new(
        data_type: DataType,
        config: &VisionPositionEmbeddingConfig,
        model_dim: u32,
        tree: &ParameterTree<'_, B>,
        context: &B::Context,
    ) -> Result<Self, VisionPositionEmbeddingNewError<B>> {
        let num_positions = config.num_positions;
        let side = num_positions.isqrt();
        if side * side != num_positions {
            return Err(VisionPositionEmbeddingNewError::NonSquareTable(num_positions));
        }

        // The GPU kernels add 4 consecutive channels per thread
        if !model_dim.is_multiple_of(4) {
            return Err(VisionPositionEmbeddingNewError::UnsupportedModelDim(model_dim));
        }

        let zero_padding = match config.padding {
            VisionPositionEmbeddingPadding::Nearest => false,
            VisionPositionEmbeddingPadding::Constant => true,
        };
        let width_height_order = match config.grid_order {
            VisionPositionEmbeddingGridOrder::HeightWidth => false,
            VisionPositionEmbeddingGridOrder::WidthHeight => true,
        };
        let kernel = <B::Kernels as Kernels<B>>::VisionPositionEmbeddingKernel::new(
            context,
            data_type,
            config.align_corners,
            zero_padding,
            width_height_order,
        )
        .map_err(VisionPositionEmbeddingNewError::Backend)?;
        Ok(Self {
            table: tree.read_buffer("table", &[num_positions, model_dim], data_type).await?,
            side,
            model_dim,
            kernel,
        })
    }

    pub fn encode(
        &self,
        stream: impl BufferMut<B>,
        grid: CellGrid,
        command_buffer: &mut B::Encoder,
    ) {
        let command_buffer = &mut *command_buffer.debug_group("vision embedding encode");
        self.kernel.encode(
            &self.table,
            stream,
            self.side,
            grid.width,
            grid.height,
            grid.merge_size,
            self.model_dim,
            grid.cell_count() * self.model_dim,
            command_buffer,
        );
    }
}
