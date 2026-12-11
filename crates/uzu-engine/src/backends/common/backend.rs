use std::{error::Error, ops::DerefMut};

use super::{
    Buffer, CommandBuffer, Context, CpuBuffer, GlobalBufferCpuGpu, GlobalGpuBuffer, GpuBuffer, Kernels, SparseBuffer,
};

pub trait Backend: Clone + Send + Sync + 'static {
    type Context: Context<Self>;
    type CommandBuffer: CommandBuffer<Self>;
    type DebugGroupSpan<'a>: DerefMut<Target = <Self::CommandBuffer as CommandBuffer<Self>>::Encoding> + 'a;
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
