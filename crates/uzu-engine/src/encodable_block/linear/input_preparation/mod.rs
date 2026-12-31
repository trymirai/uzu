use crate::{
    backends::common::{Backend, BufferRef, GpuBuffer, Subbuffer, kernel::ActivationFormat},
    encodable_block::linear::LinearInput,
};
mod scalar;
mod trellis_open;
pub use scalar::{InputRhtParameters, ScalarPreparation};
pub use trellis_open::OpenTrellisPreparation;

pub trait InputPreparation<B: Backend>: Send + Sync {
    fn requires_full_precision(&self) -> bool;
    fn supports_owned_input(&self) -> bool;
    fn is_identity(&self) -> bool;

    /// A fixed format is prepared inside the projection. Callers supply full precision in that case.
    fn fixed_format(&self) -> Option<ActivationFormat>;

    fn prepare(
        &self,
        input: Subbuffer<'_, dyn GpuBuffer<B>, false>,
        batch_dim: u32,
        format: ActivationFormat,
        command_buffer: &mut B::Encoder,
    ) -> Result<Option<LinearInput<B>>, B::Error>;

    fn prepare_owned(
        &self,
        input: B::ScratchBuffer,
        offset: usize,
        batch_dim: u32,
        format: ActivationFormat,
        command_buffer: &mut B::Encoder,
    ) -> Result<LinearInput<B>, B::Error>;
}

pub fn input_slice<'a, B: Backend>(
    input: impl BufferRef<B, Buffer: Sized> + 'a,
    offset: usize,
) -> Subbuffer<'a, dyn GpuBuffer<B>, false> {
    let (buffer, range) = input.subrange(offset..).parts();
    (buffer as &dyn GpuBuffer<B>).subrange(range)
}
