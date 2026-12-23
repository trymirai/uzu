use std::{error::Error, ops::DerefMut};

use super::{
    Buffer, CommandBuffer, Context, CpuBuffer, GlobalBufferCpuGpu, GlobalGpuBuffer, GpuBuffer, Kernels, SparseBuffer,
};

pub trait Backend:
    Clone
    + Send
    + Sync
    + 'static
    + BackendExt<
        // This seems redundant, but it's necessary for `B::Encoder` to actually resolve
        // to a non-opaque type (see https://github.com/rust-lang/rust/issues/152409)
        Encoder = <Self::CommandBuffer as CommandBuffer<Self>>::Encoding,
        Pending = <Self::CommandBuffer as CommandBuffer<Self>>::Pending,
    >
{
    type Context: Context<Self>;
    type CommandBuffer: CommandBuffer<Self>;
    type DebugGroupSpan<'a>: DerefMut<Target = Self::Encoder> + 'a;
    type GlobalGpuBuffer: GlobalGpuBuffer<Self>;
    type GlobalBufferCpuGpu: GlobalBufferCpuGpu<Self>;
    type ConstantBuffer: Buffer<Self> + GpuBuffer<Self> + CpuBuffer<Self>;
    type ScratchBuffer: GpuBuffer<Self>;
    type SparseBuffer: SparseBuffer<Self>;
    type AllocationPool: Send + Sync;
    type CaptureSpan: Send + Sync;
    type Kernels: Kernels<Self>;
    type Error: Error + Send;

    const NAME: &'static str;
}

/// Adds type aliases for convinience to implementors of [`Backend`].
pub trait BackendExt {
    /// Alias for [`B::CommandBuffer::Encoding`](CommandBuffer::Encoding)
    type Encoder;
    /// Alias for [`B::CommandBuffer::Pending`](CommandBuffer::Pending)
    type Pending;
}

impl<B: Backend> BackendExt for B {
    type Encoder = <B::CommandBuffer as CommandBuffer<B>>::Encoding;
    type Pending = <B::CommandBuffer as CommandBuffer<B>>::Pending;
}
