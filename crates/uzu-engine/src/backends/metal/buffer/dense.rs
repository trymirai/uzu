use std::{os::raw::c_void, ptr::NonNull, sync::atomic::Ordering};

use metal::{MTLBuffer, MTLDevice, MTLDeviceExt, MTLResidencySet, MTLResidencySetExt, MTLResourceOptions};
use objc2::{rc::Retained, runtime::ProtocolObject};

use crate::backends::{
    common::{Buffer, CpuBuffer, GlobalBufferCpuGpu, GlobalGpuBuffer, GpuBuffer, allocator::block::BlockAllocation},
    metal::{Metal, context::MetalContext, error::MetalError, metal_extensions::DeviceExt},
};

pub struct MetalDenseBuffer {
    buffer: Retained<ProtocolObject<dyn MTLBuffer>>,
    residency_set: Retained<ProtocolObject<dyn MTLResidencySet>>,
}

impl MetalDenseBuffer {
    pub(in crate::backends::metal) fn new(
        context: &MetalContext,
        size: usize,
    ) -> Result<Self, MetalError> {
        context.device.ensure_memory_available(size)?;
        let buffer = context
            .device
            .new_buffer(size, MTLResourceOptions::STORAGE_MODE_SHARED)
            .ok_or(MetalError::CannotCreateBuffer)?;

        context.residency_set.add_allocation(buffer.as_ref());
        context.residency_set.commit();
        context.residency_set.request_residency();

        context.peak_memory_usage.fetch_max(context.device.current_allocated_size(), Ordering::Relaxed);

        Ok(Self {
            buffer,
            residency_set: context.residency_set.clone(),
        })
    }

    pub(super) fn mtl_buffer(&self) -> &Retained<ProtocolObject<dyn MTLBuffer>> {
        &self.buffer
    }
}

impl Drop for MetalDenseBuffer {
    fn drop(&mut self) {
        self.residency_set.remove_allocation(self.buffer.as_ref());
        self.residency_set.commit();
    }
}

impl Buffer<Metal> for MetalDenseBuffer {
    fn size(&self) -> usize {
        self.buffer.length()
    }
}

impl GpuBuffer<Metal> for MetalDenseBuffer {}

impl CpuBuffer<Metal> for MetalDenseBuffer {
    fn cpu_ptr(&self) -> NonNull<c_void> {
        NonNull::new(self.buffer.contents()).expect("shared buffer has CPU contents")
    }
}

impl GlobalGpuBuffer<Metal> for BlockAllocation<MetalDenseBuffer> {}

impl GlobalBufferCpuGpu<Metal> for BlockAllocation<MetalDenseBuffer> {
    fn handoff(self) -> Result<Self, MetalError> {
        Ok(self)
    }
}
