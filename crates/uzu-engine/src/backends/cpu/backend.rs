use crate::backends::{
    common::{
        Backend, RetainedBuffer,
        allocator::{
            bump::BumpAllocation,
            pool::{PoolAllocation, PoolAllocator},
        },
    },
    cpu::{
        buffer::dense::CpuDenseBuffer,
        command_buffer::{CpuCommandBuffer, CpuCommandBufferEncoding},
        context::CpuContext,
        error::CpuError,
        kernel::CpuKernels,
    },
};

#[derive(Debug, Clone)]
pub struct Cpu;

impl Backend for Cpu {
    type Context = CpuContext;
    type CommandBuffer = CpuCommandBuffer;
    type DebugGroupSpan<'a> = &'a mut CpuCommandBufferEncoding;
    type GlobalGpuBuffer = RetainedBuffer<CpuDenseBuffer>;
    type GlobalBufferCpuGpu = RetainedBuffer<CpuDenseBuffer>;
    type ConstantBuffer = BumpAllocation<CpuDenseBuffer>;
    type ScratchBuffer = PoolAllocation<CpuDenseBuffer>;
    type SparseBuffer = !;
    type AllocationPool = PoolAllocator<CpuDenseBuffer>;
    type CaptureSpan = !;
    type Kernels = CpuKernels;
    type Error = CpuError;

    const NAME: &'static str = "cpu";
}
