use core::mem::transmute;

use metal::MTLComputePipelineDescriptor;
use objc2::{
    ffi::objc_msgSend,
    runtime::{Bool, Sel},
    sel,
};

// MTLForwardProgressUsageSIMDGroupParallel (macOS 27.0 Metal/MTLPipeline.h).
const MTL_FORWARD_PROGRESS_USAGE_SIMDGROUP_PARALLEL: isize = 2;

pub trait ComputePipelineDescriptorExt {
    fn set_simdgroup_parallel_forward_progress(&self);

    fn set_optimize_for_persistent_kernel(
        &self,
        optimize: bool,
    );
}

impl ComputePipelineDescriptorExt for MTLComputePipelineDescriptor {
    fn set_simdgroup_parallel_forward_progress(&self) {
        let send: unsafe extern "C" fn(*const Self, Sel, isize) = unsafe { transmute(objc_msgSend as *const ()) };
        unsafe {
            send(
                std::ptr::from_ref(self),
                sel!(setForwardProgressUsage:),
                MTL_FORWARD_PROGRESS_USAGE_SIMDGROUP_PARALLEL,
            )
        };
    }

    fn set_optimize_for_persistent_kernel(
        &self,
        optimize: bool,
    ) {
        let send: unsafe extern "C" fn(*const Self, Sel, Bool) = unsafe { transmute(objc_msgSend as *const ()) };
        unsafe { send(std::ptr::from_ref(self), sel!(setOptimizeForPersistentKernel:), Bool::new(optimize)) };
    }
}
