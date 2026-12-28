use std::{ops::Range, os::raw::c_void, ptr::NonNull, sync::Arc};

use ash::vk;
use vk_mem::Alloc;

use crate::backends::{
    common::{
        Buffer, BufferRef, CommandBufferEncoding, CommandBufferExecutable, Context, CpuBuffer, GlobalBufferCpuGpu,
        GlobalGpuBuffer, GpuBuffer, SparseBuffer, Subbuffer,
        allocator::{bump::BumpAllocation, pool::PoolAllocation},
    },
    vulkan::{Error, VkBufferError, VkContext, VkDevice, Vulkan},
};

const BUFFER_USAGE: vk::BufferUsageFlags = vk::BufferUsageFlags::from_raw(
    vk::BufferUsageFlags::STORAGE_BUFFER.as_raw()
        | vk::BufferUsageFlags::TRANSFER_SRC.as_raw()
        | vk::BufferUsageFlags::TRANSFER_DST.as_raw()
        | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS.as_raw(),
);

// Android and Linux integrated GPUs share system RAM; keep 1 GiB free so LMKD/OOM does not kill the process.
#[cfg(any(target_os = "linux", target_os = "android"))]
const SYSTEM_MEMORY_RESERVE: u64 = 1 << 30;

#[cfg(any(target_os = "linux", target_os = "android"))]
fn available_system_memory() -> std::io::Result<u64> {
    std::fs::read_to_string("/proc/meminfo")?
        .lines()
        .find_map(|line| line.strip_prefix("MemAvailable:"))
        .and_then(|rest| rest.trim().strip_suffix("kB"))
        .and_then(|kb| kb.trim().parse::<u64>().ok())
        .map(|kb| kb * 1024)
        .ok_or(std::io::ErrorKind::InvalidData.into())
}

pub struct VkBuffer {
    device: Arc<VkDevice>,
    allocation: vk_mem::Allocation,
    buffer: vk::Buffer,
    device_address: vk::DeviceAddress,
    mapped: Option<NonNull<c_void>>,
    size: usize,
}

// VMA synchronizes its internal allocator state, and `mapped` is a persistent mapping valid for `allocation`'s lifetime.
unsafe impl Send for VkBuffer {}
unsafe impl Sync for VkBuffer {}

impl VkBuffer {
    pub fn new(
        context: &VkContext,
        size: usize,
    ) -> Result<Arc<Self>, Error> {
        Self::allocate(context, size, &device_local_info(context, vk_mem::AllocationCreateFlags::empty()))
    }

    fn allocate(
        context: &VkContext,
        size: usize,
        allocation_info: &vk_mem::AllocationCreateInfo,
    ) -> Result<Arc<Self>, Error> {
        if size == 0 {
            return Err(VkBufferError::Empty.into());
        }
        let device = context.device();
        let bytes = size as u64;
        let limit = device.physical_device.limits.max_buffer_size;
        // Trellis windows load aligned words up to 3 bytes past the last code; 16 bytes covers every aligned load.
        let allocated_bytes =
            bytes.checked_next_multiple_of(16).filter(|&rounded| rounded <= limit).ok_or(VkBufferError::TooLarge {
                size: bytes,
                limit,
            })?;
        let buffer_info = vk::BufferCreateInfo::default().size(allocated_bytes).usage(BUFFER_USAGE);
        let finish = |(buffer, allocation): (vk::Buffer, vk_mem::Allocation)| -> Arc<Self> {
            let mapped = NonNull::new(device.memory_allocator.get_allocation_info(&allocation).mapped_data);
            let device_address =
                unsafe { device.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer)) };
            Arc::new(Self {
                device: device.clone(),
                allocation,
                buffer,
                device_address,
                mapped,
                size,
            })
        };
        #[cfg(any(target_os = "linux", target_os = "android"))]
        let fast_info = vk_mem::AllocationCreateInfo {
            flags: allocation_info.flags | vk_mem::AllocationCreateFlags::NEVER_ALLOCATE,
            ..allocation_info.clone()
        };
        for reap in [false, true] {
            if reap {
                context.command_queue().wait_for_reap()?;
            }
            #[cfg(any(target_os = "linux", target_os = "android"))]
            if device.physical_device.is_integrated() {
                // Try zero-syscall suballocation from existing VMA blocks before consulting /proc/meminfo.
                if let Ok(created) = unsafe { device.memory_allocator.create_buffer(&buffer_info, &fast_info) } {
                    return Ok(finish(created));
                }
                let available = available_system_memory().map_err(VkBufferError::SystemMemory)?;
                if allocated_bytes.saturating_add(SYSTEM_MEMORY_RESERVE) > available {
                    if !reap {
                        continue;
                    }
                    return Err(VkBufferError::DoesNotFit {
                        size: bytes,
                        available: Some(available),
                    }
                    .into());
                }
            }
            match unsafe { device.memory_allocator.create_buffer(&buffer_info, allocation_info) } {
                Ok(created) => return Ok(finish(created)),
                Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY) if !reap => continue,
                Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY | vk::Result::ERROR_OUT_OF_HOST_MEMORY) => {
                    return Err(VkBufferError::DoesNotFit {
                        size: bytes,
                        available: None,
                    }
                    .into());
                },
                Err(result) => return Err(VkBufferError::Allocation(result).into()),
            }
        }
        unreachable!()
    }

    pub fn buffer(&self) -> vk::Buffer {
        self.buffer
    }

    pub fn device_address(&self) -> vk::DeviceAddress {
        self.device_address
    }

    pub fn subbuffer<'a>(buffer: impl BufferRef<Vulkan> + 'a) -> Subbuffer<'a, Arc<VkBuffer>, false> {
        let (buffer, range) = buffer.parts();
        let (vk, range) = Self::resolve(buffer, range);
        vk.subrange(range.start as usize..range.end as usize)
    }

    pub fn is_aligned(
        buffer: impl BufferRef<Vulkan>,
        bytes: u64,
    ) -> bool {
        let (buffer, range) = buffer.parts();
        let (vk, range) = Self::resolve(buffer, range);
        (vk.device_address() + range.start).is_multiple_of(bytes)
    }

    pub fn resolve(
        buffer: &(impl Buffer<Vulkan> + ?Sized),
        range: std::range::Range<usize>,
    ) -> (&Arc<VkBuffer>, Range<u64>) {
        let buffer = buffer.as_any();
        let (buffer, offset) = if let Some(buffer) = buffer.downcast_ref::<Arc<VkBuffer>>() {
            (buffer, 0)
        } else if let Some(allocation) = buffer.downcast_ref::<PoolAllocation<Arc<VkBuffer>>>() {
            (allocation.page(), allocation.range().start)
        } else if let Some(allocation) = buffer.downcast_ref::<BumpAllocation<PoolAllocation<VkHostBuffer>>>() {
            (allocation.page().page().buffer(), allocation.page().range().start + allocation.range().start)
        } else if let Some(allocation) = buffer.downcast_ref::<PoolAllocation<VkHostBuffer>>() {
            (allocation.page().buffer(), allocation.range().start)
        } else if let Some(buffer) = buffer.downcast_ref::<VkHostBuffer>() {
            (buffer.buffer(), 0)
        } else {
            unreachable!("unsupported Vulkan buffer type")
        };
        (buffer, (offset + range.start) as u64..(offset + range.end) as u64)
    }
}

impl Drop for VkBuffer {
    fn drop(&mut self) {
        unsafe { self.device.memory_allocator.destroy_buffer(self.buffer, &mut self.allocation) };
    }
}

// Device-local memory; on discrete GPUs it fails instead of spilling into system memory over PCIe.
fn device_local_info(
    context: &VkContext,
    flags: vk_mem::AllocationCreateFlags,
) -> vk_mem::AllocationCreateInfo {
    let within_budget = if context.device().physical_device.is_discrete() {
        vk_mem::AllocationCreateFlags::WITHIN_BUDGET
    } else {
        vk_mem::AllocationCreateFlags::empty()
    };
    vk_mem::AllocationCreateInfo {
        usage: vk_mem::MemoryUsage::AutoPreferDevice,
        flags: flags | within_budget,
        required_flags: vk::MemoryPropertyFlags::DEVICE_LOCAL,
        ..Default::default()
    }
}

impl Buffer<Vulkan> for Arc<VkBuffer> {
    fn size(&self) -> usize {
        self.size
    }
}

impl GpuBuffer<Vulkan> for Arc<VkBuffer> {}

impl GlobalGpuBuffer<Vulkan> for Arc<VkBuffer> {}

// Persistently mapped HOST_VISIBLE | HOST_COHERENT buffer for pooled constants, readbacks, and discrete staging.
pub struct VkHostBuffer(Arc<VkBuffer>);

impl VkHostBuffer {
    pub fn upload(
        context: &VkContext,
        size: usize,
    ) -> Result<Self, Error> {
        Self::new(context, size, vk_mem::AllocationCreateFlags::HOST_ACCESS_SEQUENTIAL_WRITE)
    }

    pub fn readback(
        context: &VkContext,
        size: usize,
    ) -> Result<Self, Error> {
        Self::new(context, size, vk_mem::AllocationCreateFlags::HOST_ACCESS_RANDOM)
    }

    fn new(
        context: &VkContext,
        size: usize,
        host_access: vk_mem::AllocationCreateFlags,
    ) -> Result<Self, Error> {
        let allocation_info = vk_mem::AllocationCreateInfo {
            usage: vk_mem::MemoryUsage::AutoPreferHost,
            flags: vk_mem::AllocationCreateFlags::MAPPED | host_access,
            required_flags: vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            ..Default::default()
        };
        Ok(Self(VkBuffer::allocate(context, size, &allocation_info)?))
    }

    pub fn buffer(&self) -> &Arc<VkBuffer> {
        &self.0
    }
}

impl Buffer<Vulkan> for VkHostBuffer {
    fn size(&self) -> usize {
        self.0.size()
    }
}

impl GpuBuffer<Vulkan> for VkHostBuffer {}

impl CpuBuffer<Vulkan> for VkHostBuffer {
    fn cpu_ptr(&self) -> NonNull<c_void> {
        self.0.mapped.expect("VMA maps host-visible MAPPED allocations")
    }
}

// CPU-writable upload buffer: zero-copy on UMA/ReBAR, throttled host staging copy on discrete GPUs.
pub enum VkBufferCpuGpu {
    Direct(Arc<VkBuffer>),
    Staged {
        context: Arc<VkContext>,
        device: Arc<VkBuffer>,
        staging: VkHostBuffer,
    },
}

impl VkBufferCpuGpu {
    pub fn new(
        context: &VkContext,
        size: usize,
    ) -> Result<Self, Error> {
        let allocation_info = vk_mem::AllocationCreateInfo {
            preferred_flags: vk::MemoryPropertyFlags::HOST_COHERENT,
            ..device_local_info(
                context,
                vk_mem::AllocationCreateFlags::MAPPED
                    | vk_mem::AllocationCreateFlags::HOST_ACCESS_SEQUENTIAL_WRITE
                    | vk_mem::AllocationCreateFlags::HOST_ACCESS_ALLOW_TRANSFER_INSTEAD,
            )
        };
        let device = VkBuffer::allocate(context, size, &allocation_info)?;
        if device.mapped.is_some() {
            return Ok(Self::Direct(device));
        }
        context.command_queue().wait_for_staging_budget(size)?;
        let staging = VkHostBuffer::upload(context, size)?;
        Ok(Self::Staged {
            context: context.arc(),
            device,
            staging,
        })
    }
}

impl Buffer<Vulkan> for VkBufferCpuGpu {
    fn size(&self) -> usize {
        match self {
            Self::Direct(buffer)
            | Self::Staged {
                device: buffer,
                ..
            } => buffer.size(),
        }
    }
}

impl CpuBuffer<Vulkan> for VkBufferCpuGpu {
    fn cpu_ptr(&self) -> NonNull<c_void> {
        match self {
            Self::Direct(buffer) => buffer.mapped.expect("direct upload buffer is mapped"),
            Self::Staged {
                staging,
                ..
            } => staging.cpu_ptr(),
        }
    }
}

impl GlobalBufferCpuGpu<Vulkan> for VkBufferCpuGpu {
    fn handoff(self) -> Result<Arc<VkBuffer>, Error> {
        match self {
            Self::Direct(buffer) => {
                // No-op when the chosen memory type is HOST_COHERENT.
                buffer
                    .device
                    .memory_allocator
                    .flush_allocation(&buffer.allocation, 0, vk::WHOLE_SIZE)
                    .map_err(VkBufferError::Allocation)?;
                Ok(buffer)
            },
            Self::Staged {
                context,
                mut device,
                staging,
            } => {
                let mut encoding = context.create_command_buffer(None, None)?;
                encoding.encode_copy(&staging, &mut device);
                encoding.end_encoding().submit();
                Ok(device)
            },
        }
    }
}

pub enum VkSparseBuffer {}

impl Buffer<Vulkan> for VkSparseBuffer {
    fn size(&self) -> usize {
        match *self {}
    }
}

impl GpuBuffer<Vulkan> for VkSparseBuffer {}

impl SparseBuffer<Vulkan> for VkSparseBuffer {
    fn map(
        &mut self,
        _until: usize,
    ) -> Result<(), Error> {
        match *self {}
    }

    fn page_size(&self) -> usize {
        match *self {}
    }

    fn map_range(
        &mut self,
        _range: std::range::Range<usize>,
    ) -> Result<(), Error> {
        match *self {}
    }

    fn unmap_range(
        &mut self,
        _range: std::range::Range<usize>,
    ) {
        match *self {}
    }

    fn mapped_bytes(&self) -> usize {
        match *self {}
    }
}
