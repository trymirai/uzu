use std::{
    convert::Infallible,
    path::Path,
    sync::{Arc, Weak},
};

use bytemuck::AnyBitPattern;

use crate::backends::{
    common::{
        Backend, BufferRef, CommandBufferEncoding, CommandBufferExecutable, CommandBufferPending, Context, CpuBuffer,
        DeviceCapabilities, allocator::pool::PoolAllocator,
    },
    vulkan::{
        Error, VkBuffer, VkBufferCpuGpu, VkCommandBufferEncoding, VkCommandQueue, VkDevice, VkHostBuffer, VkPipelines,
        VkSparseBuffer, Vulkan, command_buffer::UNREPORTED_CORES,
    },
};

pub struct VkContext {
    // Drop order is load-bearing: `command_queue` drains all in-flight GPU work first,
    // then `pipelines` and host pools drop their Vulkan handles, then `device` tears down VMA/device/instance.
    command_queue: VkCommandQueue,
    pipelines: Arc<VkPipelines>,
    constant_pool: Arc<PoolAllocator<VkHostBuffer>>,
    readback_pool: Arc<PoolAllocator<VkHostBuffer>>,
    device: Arc<VkDevice>,
    weak_self: Weak<VkContext>,
}

impl VkContext {
    pub fn arc(&self) -> Arc<Self> {
        self.weak_self.upgrade().expect("a VkContext is always owned by the Arc that created it")
    }

    pub fn device(&self) -> &Arc<VkDevice> {
        &self.device
    }

    pub fn command_queue(&self) -> &VkCommandQueue {
        &self.command_queue
    }

    pub fn pipelines(&self) -> &VkPipelines {
        &self.pipelines
    }

    pub fn constant_pool(&self) -> &Arc<PoolAllocator<VkHostBuffer>> {
        &self.constant_pool
    }
}

impl Context for VkContext {
    type Backend = Vulkan;

    async fn new() -> Result<Arc<Self>, Error> {
        let is_bench = std::env::args().any(|arg| arg == "--bench");
        let validation = cfg!(test) && !is_bench && !cfg!(target_os = "android");
        let device = Arc::new(VkDevice::new(validation)?);
        // Unit tests compile pipelines isolated from the persistent user cache.
        let pipeline_cache_path = (is_bench || !cfg!(test)).then(dirs::home_dir).flatten().map(|home| {
            home.join(".cache").join("uzu").join(format!("vulkan-pipeline-cache-{}.bin", env!("UZU_VULKAN_SPIRV_HASH")))
        });
        let pipelines = Arc::new(VkPipelines::new(device.clone(), pipeline_cache_path)?);
        let command_queue = VkCommandQueue::new(device.clone(), pipelines.clone())?;
        Ok(Arc::new_cyclic(|weak_self| Self {
            command_queue,
            pipelines,
            constant_pool: PoolAllocator::new(),
            readback_pool: PoolAllocator::new(),
            device,
            weak_self: weak_self.clone(),
        }))
    }

    fn device_name(&self) -> Option<&str> {
        Some(&self.device.physical_device.name)
    }

    fn gpu_core_count(&self) -> u32 {
        self.device.physical_device.gpu_core_count.unwrap_or(UNREPORTED_CORES)
    }

    fn create_command_buffer(
        &self,
        name: Option<&str>,
        allocation_pool: Option<Arc<<Vulkan as Backend>::AllocationPool>>,
    ) -> Result<VkCommandBufferEncoding, Error> {
        let allocation_pool = allocation_pool.unwrap_or_else(|| self.create_allocation_pool());
        VkCommandBufferEncoding::new(self.arc(), allocation_pool, name)
    }

    fn create_buffer_gpu(
        &self,
        size: usize,
    ) -> Result<Arc<VkBuffer>, Error> {
        VkBuffer::new(self, size)
    }

    fn create_buffer_cpu_gpu(
        &self,
        size: usize,
    ) -> Result<VkBufferCpuGpu, Error> {
        VkBufferCpuGpu::new(self, size)
    }

    fn create_sparse_buffer(
        &self,
        _capacity: usize,
    ) -> Result<VkSparseBuffer, Error> {
        Err(Error::NotSupported)
    }

    async fn copyout<T: AnyBitPattern>(
        &self,
        buffer: impl BufferRef<Backend = Vulkan, Buffer = Arc<VkBuffer>>,
    ) -> Result<Vec<T>, Error> {
        let size = buffer.size();
        if size == 0 {
            return Ok(Vec::new());
        }
        let mut readback = self.readback_pool.allocate(size, |size| VkHostBuffer::readback(self, size))?;
        let mut encoding = self.create_command_buffer(None, None)?;
        encoding.encode_copy(buffer, &mut readback);
        encoding.end_encoding().submit().wait_until_completed().await?;
        Ok(readback.copyout())
    }

    fn create_allocation_pool(&self) -> Arc<<Vulkan as Backend>::AllocationPool> {
        PoolAllocator::new()
    }

    fn peak_memory_usage(&self) -> Option<usize> {
        None
    }

    fn start_capture(
        &self,
        _output_path: &Path,
    ) -> Result<Infallible, Error> {
        Err(Error::NotSupported)
    }

    fn device_capabilities(&self) -> DeviceCapabilities {
        DeviceCapabilities::empty()
    }
}
