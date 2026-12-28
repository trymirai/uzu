use std::{os::raw::c_void, ptr::NonNull};

use crate::backends::{
    common::{Backend, CpuBuffer, GpuBuffer, RetainedBufferPool},
    cpu::{Cpu, buffer::dense::CpuDenseBuffer},
};

pub mod dense;

pub(super) trait CpuBufferExt: GpuBuffer<Cpu> {
    fn cpu_address_and_retain(
        &self,
        pool: &mut RetainedBufferPool<CpuDenseBuffer>,
    ) -> NonNull<c_void> {
        let buffer = self.as_any();
        if let Some(buffer) = buffer.downcast_ref::<<Cpu as Backend>::GlobalGpuBuffer>() {
            pool.retain(buffer);
            buffer.cpu_ptr()
        } else if let Some(buffer) = buffer.downcast_ref::<<Cpu as Backend>::ConstantBuffer>() {
            buffer.cpu_ptr()
        } else if let Some(buffer) = buffer.downcast_ref::<<Cpu as Backend>::ScratchBuffer>() {
            buffer.cpu_ptr()
        } else {
            unreachable!("Unsupported Cpu buffer type")
        }
    }
}

impl<T: GpuBuffer<Cpu> + ?Sized> CpuBufferExt for T {}
