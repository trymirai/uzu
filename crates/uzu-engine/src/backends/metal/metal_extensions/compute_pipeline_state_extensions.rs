use core::mem::transmute;

use metal::{MTLComputePipelineState, MTLSize};
use objc2::{
    ffi::objc_msgSend,
    runtime::{ProtocolObject, Sel},
    sel,
};

pub trait ComputePipelineStateExt {
    /// Returns `recommendedPersistentThreadgroupsPerGridForThreadsPerThreadgroup:`,
    /// or `0` on GPUs that do not report a persistent-grid recommendation (pre-Apple11)
    /// or when not compiled with `optimizeForPersistentKernel`.
    fn recommended_persistent_threadgroups_per_grid(
        &self,
        threads_per_threadgroup: MTLSize,
    ) -> usize;
}

impl ComputePipelineStateExt for ProtocolObject<dyn MTLComputePipelineState> {
    fn recommended_persistent_threadgroups_per_grid(
        &self,
        threads_per_threadgroup: MTLSize,
    ) -> usize {
        let send: unsafe extern "C" fn(*const Self, Sel, MTLSize) -> usize =
            unsafe { transmute(objc_msgSend as *const ()) };
        unsafe {
            send(
                std::ptr::from_ref(self),
                sel!(recommendedPersistentThreadgroupsPerGridForThreadsPerThreadgroup:),
                threads_per_threadgroup,
            )
        }
    }
}
