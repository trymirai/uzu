use std::{path::Path, sync::Arc};

use bytemuck::AnyBitPattern;

use crate::backends::common::{Backend, BufferRef, DeviceCapabilities, Encoder};

pub trait Context<B: Backend>: Sized + Send + Sync {
    fn new() -> impl Future<Output = Result<Arc<Self>, B::Error>> + Send;

    fn device_name(&self) -> Option<&str>;

    fn create_command_buffer(
        &self,
        name: Option<&str>,
        allocation_pool: Option<Arc<B::AllocationPool>>,
    ) -> Result<Encoder<B>, B::Error>;

    fn create_buffer_gpu(
        &self,
        size: usize,
    ) -> Result<B::GlobalGpuBuffer, B::Error>;

    fn create_buffer_cpu_gpu(
        &self,
        size: usize,
    ) -> Result<B::GlobalBufferCpuGpu, B::Error>;

    fn create_sparse_buffer(
        &self,
        capacity: usize,
    ) -> Result<B::SparseBuffer, B::Error>;

    fn copyout<T: AnyBitPattern>(
        &self,
        buffer: impl BufferRef<B, Buffer = B::GlobalGpuBuffer>,
    ) -> impl Future<Output = Result<Vec<T>, B::Error>> + Send;

    fn create_allocation_pool(&self) -> Arc<B::AllocationPool>;

    fn peak_memory_usage(&self) -> Option<usize>;

    fn memory_limit(&self) -> Option<usize>;

    fn start_capture(
        &self,
        output_path: &Path,
    ) -> Result<B::CaptureSpan, B::Error>;

    fn device_capabilities(&self) -> DeviceCapabilities;
}
