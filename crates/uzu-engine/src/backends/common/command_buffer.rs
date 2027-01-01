use std::{mem::size_of_val, range::Range, time::Duration};

use bytemuck::{AnyBitPattern, NoUninit};

use crate::{
    backends::common::{Backend, BufferMut, BufferRef, CpuBuffer, TimestampSpan},
    data_type::DataType,
    utils::size_for_shape::size_for_shape,
};

pub trait CommandBuffer<B: Backend> {
    type Encoding: CommandBufferEncoding<B>;
    type Executable: CommandBufferExecutable<B>;
    type Pending: CommandBufferPending<B>;
    type Completed: CommandBufferCompleted<B>;
}

/// A range of GPU addresses of which a dispatch writes only the first `row_bytes` of every `stride` bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RowWrites {
    pub range: Range<u64>,
    pub row_bytes: u64,
    pub stride: u64,
}

impl RowWrites {
    /// Every row is tracked by itself, so many rows would cost more CPU time than running them alongside saves.
    const MAX_ROWS: u64 = 64;

    pub fn new(
        range: Range<u64>,
        row_bytes: u64,
        stride: u64,
    ) -> Option<Self> {
        let separate = 0 < row_bytes && row_bytes < stride;
        (separate && (range.end - range.start).div_ceil(stride) <= Self::MAX_ROWS).then_some(Self {
            range,
            row_bytes,
            stride,
        })
    }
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

    /// For `with_row_writes`: dispatches write only the first `row_bytes` of every `stride` bytes of `output`.
    fn row_writes(
        &self,
        _output: impl BufferMut<B>,
        _row_bytes: usize,
        _stride: usize,
    ) -> Option<RowWrites> {
        None
    }

    /// Lets the dispatches of `encode` run alongside others that use the rest of these rows.
    fn with_row_writes<R>(
        &mut self,
        _rows: Option<RowWrites>,
        encode: impl FnOnce(&mut Self) -> R,
    ) -> R
    where
        Self: Sized,
    {
        encode(self)
    }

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
    fn submit(self) -> B::Pending;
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
