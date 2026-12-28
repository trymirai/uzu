use std::{
    collections::HashMap,
    path::Path,
    sync::{
        Arc, OnceLock, Weak,
        atomic::{AtomicU64, AtomicUsize, Ordering},
    },
};

use metal::{
    MTL4CommandAllocator, MTL4CommandQueue, MTL4CommandQueueDescriptor, MTLCaptureTarget, MTLComputePipelineState,
    MTLDevice, MTLDeviceExt, MTLEvent, MTLEventExt, MTLFunctionConstantValues, MTLGPUFamily, MTLLibrary,
    MTLResidencySet, MTLResidencySetDescriptor, MTLSharedEvent, MTLSparsePageSize,
};
use objc2::{rc::Retained, runtime::ProtocolObject};
use parking_lot::Mutex;

use crate::backends::{
    common::{
        Backend, BufferRef, Context, CpuBuffer, DeviceCapabilities, RetainedBuffer,
        allocator::{
            block::{BlockAllocation, BlockAllocator},
            pool::PoolAllocator,
        },
        capture_matcher::CAPTURE_MATCHER,
    },
    metal::{
        Metal,
        buffer::{dense::MetalDenseBuffer, sparse::MetalSparseBuffer},
        capture::MetalCaptureSpan,
        command_buffer::MetalCommandBufferEncoding,
        decompression,
        error::MetalError,
        heaps::MetalHeaps,
        kernel::{BlitCopyMetalKernel, BlitFillMetalKernel},
        metal_extensions::{DeviceExt, LibraryPipelineExtensions},
        timestamp_recorder::MetalGpuClock,
    },
};

pub(super) struct SparseState {
    pub did_ops: bool,
    pub event_value: u64,
    /// Last value of `compute_event` and `release_event`.
    pub release_value: u64,
}

pub struct MetalContext {
    pub device: Retained<ProtocolObject<dyn MTLDevice>>,
    pub gpu_core_count: u32,
    pub supports_dynamic_caching: bool,
    pub supports_mxu: bool,
    pub supports_mxu_narrow_tile_sizes: bool,
    pub supports_simdgroup_parallel_forward_progress: bool,
    pub device_name: String,
    pub(super) residency_set: Retained<ProtocolObject<dyn MTLResidencySet>>,
    pub command_queue: Retained<ProtocolObject<dyn MTL4CommandQueue>>,
    pub(super) sparse_queue: Retained<ProtocolObject<dyn MTL4CommandQueue>>,
    pub(super) sparse_event: Retained<ProtocolObject<dyn MTLEvent>>,
    /// Compute work submitted before an unmap is done.
    pub(super) compute_event: Retained<ProtocolObject<dyn MTLEvent>>,
    /// The unmap is done.
    pub(super) release_event: Retained<ProtocolObject<dyn MTLSharedEvent>>,
    pub(super) sparse_state: Mutex<SparseState>,
    pub(super) block_allocator: Arc<BlockAllocator<MetalDenseBuffer>>,
    pub(super) heaps: Arc<MetalHeaps>,
    pub(super) peak_memory_usage: Arc<AtomicUsize>,
    next_command_buffer_id: AtomicU64,
    pub(super) command_allocator_cache: Mutex<Vec<Retained<ProtocolObject<dyn MTL4CommandAllocator>>>>,
    library_cache: Mutex<HashMap<usize, Retained<ProtocolObject<dyn MTLLibrary>>>>,
    pipeline_cache: Mutex<HashMap<String, Retained<ProtocolObject<dyn MTLComputePipelineState>>>>,
    pub(super) blit_copy: [OnceLock<BlitCopyMetalKernel>; 3],
    pub(super) blit_fill: [OnceLock<BlitFillMetalKernel>; 2],
    gpu_clock: OnceLock<MetalGpuClock>,
    weak_self: Weak<MetalContext>,
}

impl MetalContext {
    pub(super) fn next_command_buffer_id(&self) -> u64 {
        self.next_command_buffer_id.fetch_add(1, Ordering::Relaxed)
    }

    pub(super) fn allocate_block(
        &self,
        size: usize,
    ) -> Result<BlockAllocation<MetalDenseBuffer>, MetalError> {
        self.block_allocator.allocate(size, |size| MetalDenseBuffer::new(&self.weak_self.upgrade().unwrap(), size))
    }

    pub(super) fn gpu_clock(&self) -> &MetalGpuClock {
        self.gpu_clock.get_or_init(|| MetalGpuClock::sample(&self.device))
    }

    fn library(
        &self,
        data: &'static [u8],
        compressed: bool,
    ) -> Result<Retained<ProtocolObject<dyn MTLLibrary>>, MetalError> {
        // `data` always comes from an `include_bytes!` constant, so its address is a stable, unique key.
        let key = data.as_ptr() as usize;
        if let Some(library) = self.library_cache.lock().get(&key) {
            return Ok(library.clone());
        }

        let maybe_uncompressed_data_owned;
        let data = if compressed {
            maybe_uncompressed_data_owned = decompression::decompress(data);
            &maybe_uncompressed_data_owned
        } else {
            data
        };

        let library = self
            .device
            .new_library_with_data(data)
            .map_err(|nserror| MetalError::CannotCreateLibrary(nserror.to_string()))?;
        self.library_cache.lock().insert(key, library.clone());

        Ok(library)
    }

    pub(super) fn compute_pipeline_state(
        &self,
        library_data: &'static [u8],
        library_compressed: bool,
        cache_key: &str,
        function_name: &str,
        constants: Option<&MTLFunctionConstantValues>,
        persistent: bool,
    ) -> Result<Retained<ProtocolObject<dyn MTLComputePipelineState>>, MetalError> {
        if let Some(pipeline) = self.pipeline_cache.lock().get(cache_key) {
            return Ok(pipeline.clone());
        }

        let library = self.library(library_data, library_compressed)?;
        let pipeline = library.compute_pipeline_state(function_name, constants, Some(cache_key), persistent)?;
        self.pipeline_cache.lock().insert(cache_key.to_string(), pipeline.clone());

        Ok(pipeline)
    }
}

impl Context<Metal> for MetalContext {
    async fn new() -> Result<Arc<Self>, MetalError> {
        if CAPTURE_MATCHER.enabled() {
            unsafe {
                std::env::set_var("METAL_CAPTURE_ENABLED", "1");
            }
        }

        let device = <dyn MTLDevice>::system_default().ok_or(MetalError::CannotOpenDevice)?;

        let device_name = device.name();
        let gpu_core_count = device.gpu_core_count();
        let supports_dynamic_caching = device.supports_family(MTLGPUFamily::Apple9);
        let supports_mxu = device.supports_mxu();
        let supports_mxu_narrow_tile_sizes = device.supports_mxu_narrow_tile_sizes();
        let supports_simdgroup_parallel_forward_progress = device.supports_simdgroup_parallel_forward_progress();

        let peak_memory_usage = Arc::new(AtomicUsize::new(0));

        let residency_set_descriptor = MTLResidencySetDescriptor::new();
        residency_set_descriptor.set_initial_capacity(1024);
        let residency_set = device
            .new_residency_set_with_descriptor(&residency_set_descriptor)
            .map_err(|nserror| MetalError::CannotCreateResidencySet(nserror.to_string()))?;

        let queue_descriptor = MTL4CommandQueueDescriptor::new();
        queue_descriptor.set_label(Some("compute queue"));
        let command_queue = device
            .new_mtl4_command_queue_with_descriptor(&queue_descriptor)
            .map_err(|_| MetalError::CannotCreateCommandQueue)?;
        command_queue.add_residency_set(&residency_set);

        queue_descriptor.set_label(Some("sparse queue"));
        let sparse_queue = device
            .new_mtl4_command_queue_with_descriptor(&queue_descriptor)
            .map_err(|_| MetalError::CannotCreateCommandQueue)?;

        let sparse_event = device.new_event().ok_or(MetalError::CannotCreateEvent)?;
        sparse_event.set_label(Some("sparse event"));
        let compute_event = device.new_event().ok_or(MetalError::CannotCreateEvent)?;
        compute_event.set_label(Some("compute event"));
        let release_event = device.new_shared_event().ok_or(MetalError::CannotCreateEvent)?;
        release_event.set_label(Some("sparse release event"));

        let sparse_state = SparseState {
            did_ops: false,
            event_value: 0,
            release_value: 0,
        };

        // Sub-allocate buffers up to 1 MiB from shared backing buffers.
        let min_backing_buffer_size = 1024 * 1024;
        // Cache up to 64 MiB of empty backing buffers before releasing MTLBuffers.
        let max_empty_bytes = 64 * 1024 * 1024;
        let block_allocator = BlockAllocator::new(min_backing_buffer_size, max_empty_bytes);

        // Memory goes back to the system by whole heaps, so with large ones a cache that gives up scattered pages would
        // free none.
        let pages_per_heap = 16;
        let heaps =
            MetalHeaps::new(device.clone(), peak_memory_usage.clone(), MTLSparsePageSize::SIZE_256, pages_per_heap);

        Ok(Arc::new_cyclic(|weak_self: &Weak<Self>| Self {
            device,
            gpu_core_count,
            supports_dynamic_caching,
            supports_mxu,
            supports_mxu_narrow_tile_sizes,
            supports_simdgroup_parallel_forward_progress,
            device_name,
            residency_set,
            command_queue,
            sparse_queue,
            sparse_event,
            compute_event,
            release_event,
            sparse_state: Mutex::new(sparse_state),
            block_allocator,
            heaps,
            peak_memory_usage,
            next_command_buffer_id: AtomicU64::new(1),
            command_allocator_cache: Mutex::new(Vec::with_capacity(32)),
            library_cache: Mutex::new(HashMap::new()),
            pipeline_cache: Mutex::new(HashMap::new()),
            blit_copy: std::array::from_fn(|_| OnceLock::new()),
            blit_fill: std::array::from_fn(|_| OnceLock::new()),
            gpu_clock: OnceLock::new(),
            weak_self: weak_self.clone(),
        }))
    }

    fn device_name(&self) -> Option<&str> {
        Some(&self.device_name)
    }

    fn create_command_buffer(
        &self,
        name: Option<&str>,
        allocation_pool: Option<Arc<<Metal as Backend>::AllocationPool>>,
    ) -> Result<MetalCommandBufferEncoding, MetalError> {
        MetalCommandBufferEncoding::new(self.weak_self.upgrade().unwrap(), name, allocation_pool)
    }

    fn create_buffer_gpu(
        &self,
        size: usize,
    ) -> Result<<Metal as Backend>::GlobalGpuBuffer, MetalError> {
        Ok(RetainedBuffer::new(self.allocate_block(size)?))
    }

    fn create_buffer_cpu_gpu(
        &self,
        size: usize,
    ) -> Result<<Metal as Backend>::GlobalBufferCpuGpu, MetalError> {
        Ok(RetainedBuffer::new(self.allocate_block(size)?))
    }

    fn create_sparse_buffer(
        &self,
        capacity: usize,
    ) -> Result<<Metal as Backend>::SparseBuffer, <Metal as Backend>::Error> {
        MetalSparseBuffer::new(self.weak_self.upgrade().unwrap(), capacity)
    }

    async fn copyout<T: bytemuck::AnyBitPattern>(
        &self,
        buffer: impl BufferRef<Metal, Buffer = <Metal as Backend>::GlobalGpuBuffer>,
    ) -> Result<Vec<T>, MetalError> {
        let (buffer, range) = buffer.parts();
        let bytes = unsafe {
            std::slice::from_raw_parts(buffer.cpu_ptr().as_ptr().cast::<u8>().add(range.start), range.iter().len())
        };
        Ok(bytemuck::cast_slice(bytes).to_vec())
    }

    fn create_allocation_pool(&self) -> Arc<<Metal as Backend>::AllocationPool> {
        PoolAllocator::new()
    }

    fn peak_memory_usage(&self) -> Option<usize> {
        Some(self.peak_memory_usage.load(Ordering::Relaxed))
    }

    fn start_capture(
        &self,
        output_path: &Path,
    ) -> Result<MetalCaptureSpan, MetalError> {
        MetalCaptureSpan::new(&MTLCaptureTarget::Device(self.device.clone()), output_path)
    }

    fn device_capabilities(&self) -> DeviceCapabilities {
        let mut capabilities = DeviceCapabilities::GLOBAL_BUFFERS_CPU_ACCESSIBLE;
        if self.device.supports_placement_sparse_resources() {
            capabilities |= DeviceCapabilities::SPARSE_BUFFERS;
        }
        capabilities
    }
}
