use std::sync::Arc;

use crate::{
    backends::common::{Backend, BufferRef, Encoder, kernel::ActivationFormat},
    encodable_block::linear::LinearInput,
};
mod scalar;
mod trellis_open;
pub use scalar::{InputRhtParameters, ScalarPreparation};
pub use trellis_open::OpenTrellisPreparation;

pub enum InputPreparation<B: Backend> {
    Scalar(ScalarPreparation<B>),
    OpenTrellis(Arc<OpenTrellisPreparation<B>>),
}

impl<B: Backend> InputPreparation<B> {
    pub fn requires_full_precision(&self) -> bool {
        matches!(self, Self::Scalar(preparation) if preparation.requires_full_precision())
    }

    pub fn supports_owned_input(&self) -> bool {
        match self {
            Self::Scalar(preparation) => preparation.supports_owned_input(),
            Self::OpenTrellis(_) => true,
        }
    }

    /// Whether parts with these preparations, the same rotation and format can share one prepared input.
    pub fn shares_input(
        &self,
        other: &Self,
    ) -> bool {
        match (self, other) {
            (Self::OpenTrellis(preparation), Self::OpenTrellis(other)) => Arc::ptr_eq(preparation, other),
            (Self::Scalar(_), Self::Scalar(_)) => true,
            _ => false,
        }
    }

    pub fn is_identity(&self) -> bool {
        matches!(self, Self::Scalar(preparation) if preparation.is_identity())
    }

    pub fn select_format(
        &self,
        open_trellis_format: ActivationFormat,
        scalar_format: impl FnOnce() -> ActivationFormat,
    ) -> ActivationFormat {
        match self {
            Self::Scalar(_) => scalar_format(),
            Self::OpenTrellis(_) => open_trellis_format,
        }
    }

    pub fn prepare(
        &self,
        input: impl BufferRef<B>,
        batch_dim: u32,
        format: ActivationFormat,
        command_buffer: &mut Encoder<B>,
    ) -> Result<Option<LinearInput<B>>, B::Error> {
        match self {
            Self::Scalar(preparation) => preparation.prepare(input, batch_dim, format, command_buffer),
            Self::OpenTrellis(preparation) => preparation.prepare(input, batch_dim, command_buffer).map(Some),
        }
    }

    pub fn prepare_owned(
        &self,
        input: B::ScratchBuffer,
        offset: usize,
        batch_dim: u32,
        format: ActivationFormat,
        command_buffer: &mut Encoder<B>,
    ) -> Result<LinearInput<B>, B::Error> {
        match self {
            Self::Scalar(preparation) => preparation.prepare_owned(input, offset, batch_dim, format, command_buffer),
            Self::OpenTrellis(preparation) => {
                preparation.prepare((&input).subrange(offset..), batch_dim, command_buffer)
            },
        }
    }
}
