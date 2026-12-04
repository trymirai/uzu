use std::{
    convert::Infallible,
    path::Path,
    sync::{Arc, Weak},
    thread,
};

use bytemuck::AnyBitPattern;
use futures::executor::block_on;

use crate::backends::{
    common::{
        Backend, BufferRef, CommandBufferEncoding, CommandBufferPending, Context, CpuBuffer, DeviceCapabilities,
        allocator::pool::PoolAllocator,
    },
    vulkan::{
        Error, VkBuffer, VkBufferCpuGpu, VkCommandBufferEncoding, VkCommandQueue, VkDevice, VkPipelines,
        VkSparseBuffer, Vulkan,
    },
};

pub struct VkContext {
    weak_self: Weak<VkContext>,
    device: Arc<VkDevice>,
    command_queue: VkCommandQueue,
    pipelines: VkPipelines,
    peak_memory_bytes: std::sync::atomic::AtomicUsize,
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

    pub fn wait_for_submitted(&self) -> Result<(), Error> {
        let submitted = self.create_command_buffer(None, None)?.end_encoding().try_submit()?;
        Self::wait(submitted.wait_until_completed())?;
        Ok(())
    }

    // Blocks on a future from another thread, because `block_on` panics when the caller already runs inside one.
    pub fn wait<T: Send>(future: impl Future<Output = T> + Send) -> T {
        thread::scope(|scope| scope.spawn(|| block_on(future)).join().expect("a Vulkan wait panicked"))
    }

    fn record_memory_usage(&self) -> usize {
        let Ok(budgets) = self.device.memory_allocator.get_heap_budgets() else {
            return self.peak_memory_bytes.load(std::sync::atomic::Ordering::Relaxed);
        };
        // Safety: `memory_allocator` is owned by `self.device` and lives for `&self`.
        let memory_properties = unsafe { self.device.memory_allocator.get_memory_properties() };
        let heap_count = (memory_properties.memory_heap_count as usize).min(budgets.len());
        let has_device_local = memory_properties.memory_heaps[..heap_count]
            .iter()
            .any(|heap| heap.flags.contains(ash::vk::MemoryHeapFlags::DEVICE_LOCAL));
        let current_bytes: u64 = budgets[..heap_count]
            .iter()
            .enumerate()
            .filter(|(idx, _)| {
                !has_device_local
                    || memory_properties.memory_heaps[*idx].flags.contains(ash::vk::MemoryHeapFlags::DEVICE_LOCAL)
            })
            .map(|(_, budget)| budget.usage)
            .sum();
        let current = usize::try_from(current_bytes).unwrap_or(usize::MAX);
        self.peak_memory_bytes.fetch_max(current, std::sync::atomic::Ordering::Relaxed).max(current)
    }
}

impl Context for VkContext {
    type Backend = Vulkan;

    async fn new() -> Result<Arc<Self>, Error> {
        Self::new_with_pipeline_cache(None).await
    }

    async fn new_with_pipeline_cache(pipeline_cache_dir: Option<&Path>) -> Result<Arc<Self>, Error> {
        let device = Arc::new(VkDevice::new(cfg!(test) && !cfg!(target_os = "android"))?);
        let pipeline_cache_path = pipeline_cache_dir
            .map(|dir| dir.join(format!("vulkan-pipeline-cache-{}.bin", env!("UZU_VULKAN_SPIRV_HASH"))));
        let pipelines = VkPipelines::new(device.clone(), pipeline_cache_path)?;
        let command_queue = VkCommandQueue::new(device.clone())?;
        Ok(Arc::new_cyclic(|weak_self| Self {
            weak_self: weak_self.clone(),
            device,
            command_queue,
            pipelines,
            peak_memory_bytes: std::sync::atomic::AtomicUsize::new(0),
        }))
    }

    fn device_name(&self) -> Option<&str> {
        Some(&self.device.physical_device.name)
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
        let buffer = VkBuffer::new(self, size)?;
        self.record_memory_usage();
        Ok(buffer)
    }

    fn create_buffer_cpu_gpu(
        &self,
        size: usize,
    ) -> Result<VkBufferCpuGpu, Error> {
        let buffer = VkBufferCpuGpu::staging(self.arc(), size)?;
        self.record_memory_usage();
        Ok(buffer)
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
        if buffer.size() == 0 {
            return Ok(Vec::new());
        }
        let mut readback = VkBufferCpuGpu::readback(self.arc(), buffer.size())?;
        self.record_memory_usage();
        let mut encoding = self.create_command_buffer(None, None)?;
        encoding.encode_copy(buffer, &mut readback);
        encoding.end_encoding().try_submit()?.wait_until_completed().await?;
        Ok(readback.copyout())
    }

    fn create_allocation_pool(&self) -> Arc<<Vulkan as Backend>::AllocationPool> {
        PoolAllocator::new()
    }

    fn peak_memory_usage(&self) -> Option<usize> {
        Some(self.record_memory_usage())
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
