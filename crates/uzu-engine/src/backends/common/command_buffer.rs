use std::{mem::size_of_val, time::Duration};

use bytemuck::{AnyBitPattern, NoUninit};

use crate::{
    backends::common::{Backend, BufferMut, BufferRef, CpuBuffer, TimestampSpan},
    data_type::DataType,
    utils::size_for_shape::size_for_shape,
};

pub type Encoder<B> = <<B as Backend>::CommandBuffer as CommandBuffer<B>>::Encoding;
pub type Pending<B> = <<B as Backend>::CommandBuffer as CommandBuffer<B>>::Pending;

pub trait CommandBuffer<B: Backend> {
    type Encoding: CommandBufferEncoding<B>;
    type Executable: CommandBufferExecutable<B>;
    type Pending: CommandBufferPending<B>;
    type Completed: CommandBufferCompleted<B>;
}

pub trait CommandBufferEncoding<B: Backend>: Send {
    fn context(&self) -> &B::Context;

    fn allocate_constant(
        &mut self,
        size: usize,
    ) -> Result<B::ConstantBuffer, B::Error>;

    fn allocate_constant_from_slice(
        &mut self,
        data: &[impl NoUninit + AnyBitPattern],
    ) -> Result<B::ConstantBuffer, B::Error> {
        let mut buffer = self.allocate_constant(size_of_val(data))?;
        buffer.copyin(data);
        Ok(buffer)
    }

    fn allocate_scratch(
        &mut self,
        size: usize,
    ) -> Result<B::ScratchBuffer, B::Error>;

    fn allocate_scratch_for_shape(
        &mut self,
        shape: &[u32],
        data_type: DataType,
    ) -> Result<B::ScratchBuffer, B::Error> {
        self.allocate_scratch(size_for_shape(shape, data_type))
    }

    fn encode_copy(
        &mut self,
        src: impl BufferRef<B>,
        dst: impl BufferMut<B>,
    );

    fn encode_fill(
        &mut self,
        dst: impl BufferMut<B>,
        value: u8,
    );

    #[must_use]
    fn debug_group(
        &mut self,
        name: &str,
    ) -> B::DebugGroupSpan<'_>;

    fn debug_point(
        &mut self,
        name: &str,
    );

    fn with_timestamps(self) -> Self;

    #[track_caller]
    fn end_encoding(self) -> <B::CommandBuffer as CommandBuffer<B>>::Executable;
}

pub trait CommandBufferExecutable<B: Backend>: Send {
    fn submit(self) -> Pending<B>;
}

pub trait CommandBufferPending<B: Backend>: Send {
    fn wait_until_completed(
        self
    ) -> impl Future<Output = Result<<B::CommandBuffer as CommandBuffer<B>>::Completed, B::Error>> + Send;
}

pub trait CommandBufferCompleted<B: Backend>: Send {
    fn gpu_execution_time(&self) -> Option<Duration>;

    fn timestamps(&self) -> &[TimestampSpan];
}
