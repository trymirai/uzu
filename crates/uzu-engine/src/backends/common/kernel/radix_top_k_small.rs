use crate::backends::common::{Backend, BufferMut, BufferRef, CommandBuffer};

pub const MAX_K: u32 = 512;

pub trait RadixTopKSmall<B: Backend>: Sized + Send + Sync {
    fn new(context: &B::Context) -> Result<Self, B::Error>;

    fn encode(
        &self,
        input: impl BufferRef<B>,
        output_ids: impl BufferMut<B>,
        output_scores: impl BufferMut<B>,
        rows: u32,
        columns: u32,
        k: u32,
        sorted: bool,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer<B>>::Encoding,
    ) -> Result<(), B::Error>;
}
