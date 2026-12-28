use crate::backends::{
    common::{
        Backend, RetainedBuffer,
        allocator::{
            block::BlockAllocation,
            bump::BumpAllocation,
            pool::{PoolAllocation, PoolAllocator},
        },
    },
    metal::{
        buffer::{dense::MetalDenseBuffer, sparse::MetalSparseBuffer},
        capture::MetalCaptureSpan,
        command_buffer::{MetalCommandBuffer, MetalDebugGroupSpan},
        context::MetalContext,
        error::MetalError,
        kernel::MetalKernels,
    },
};

#[derive(Debug, Clone)]
pub struct Metal;

impl Backend for Metal {
    type Context = MetalContext;
    type CommandBuffer = MetalCommandBuffer;
    type DebugGroupSpan<'a> = MetalDebugGroupSpan<'a>;
    type GlobalGpuBuffer = RetainedBuffer<BlockAllocation<MetalDenseBuffer>>;
    type GlobalBufferCpuGpu = RetainedBuffer<BlockAllocation<MetalDenseBuffer>>;
    type ConstantBuffer = BumpAllocation<BlockAllocation<MetalDenseBuffer>>;
    type ScratchBuffer = PoolAllocation<BlockAllocation<MetalDenseBuffer>>;
    type SparseBuffer = MetalSparseBuffer;
    type AllocationPool = PoolAllocator<BlockAllocation<MetalDenseBuffer>>;
    type CaptureSpan = MetalCaptureSpan;
    type Kernels = MetalKernels;
    type Error = MetalError;

    const NAME: &'static str = "metal";
}
