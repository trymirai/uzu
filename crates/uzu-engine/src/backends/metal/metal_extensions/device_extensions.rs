use core::mem::transmute;
use std::ffi::CString;

use metal::MTLDevice;
use obfstr::obfstr;
use objc2::{
    Message,
    ffi::objc_msgSend,
    runtime::{NSObjectProtocol, ProtocolObject, Sel},
};

use crate::backends::metal::error::MetalError;

#[cfg(all(not(target_os = "macos"), target_abi = ""))]
const UNTRACKED_MEMORY_RESERVE: usize = 256 << 20;

#[cfg(all(not(target_os = "macos"), target_abi = ""))]
unsafe extern "C" {
    fn os_proc_available_memory() -> usize;
}

// Used to bypass objc2's debug-mode class validation for proxy objects like
// `CaptureMTLDevice` which forward messages at the ObjC runtime level (via
// `forwardingTargetForSelector:`) but don't have the methods in their own class
// table — causing `msg_send!`'s debug check to panic even though the message
// would succeed.
//
// The caller must verify with `respondsToSelector:` first.
unsafe fn raw_msg_send<R>(
    obj: &(impl Message + ?Sized),
    sel: Sel,
) -> R {
    let object_pointer = std::ptr::from_ref(obj);
    let send: unsafe extern "C" fn(*const _, Sel) -> R = unsafe { transmute(objc_msgSend as *const ()) };
    unsafe { send(object_pointer, sel) }
}

// Registers a selector by name at runtime, so the obfuscated private selector
// names are only ever materialized at runtime — never appearing verbatim in the
// binary the way a compile-time `sel!(...)` would.
fn register_selector(name: &str) -> Sel {
    Sel::register(&CString::new(name).expect("selector name has no interior NUL byte"))
}

// Sends a zero-argument selector by (obfuscated) name, returning `fallback` when
// the device does not implement it. The `respondsToSelector:` guard is the
// safety precondition for `raw_msg_send`, which bypasses objc2's debug-mode
// class check so the send also works on the `CaptureMTLDevice` forwarding proxy
// (where a typed `msg_send!` would panic) — this is why the typed `mtl-rs`
// accessors are not used here.
fn optional_selector_value<R>(
    device: &(impl Message + NSObjectProtocol),
    name: &str,
    fallback: R,
) -> R {
    let selector = register_selector(name);
    if device.respondsToSelector(selector) {
        unsafe { raw_msg_send(device, selector) }
    } else {
        fallback
    }
}

pub trait DeviceExt: MTLDevice + Message + NSObjectProtocol + Sized {
    /// Number of GPU shader cores.
    fn gpu_core_count(&self) -> u32 {
        optional_selector_value(self, obfstr!("gpuCoreCount"), 8)
    }

    /// Whether the GPU has a Matrix eXtension Unit (neural accelerator for compute).
    /// True on M5+ (Gen18+), false on M1-M4.
    fn supports_mxu(&self) -> bool {
        optional_selector_value(self, obfstr!("supportsMXU"), false)
    }

    /// Whether the MXU supports narrow tile sizes (8x16x16 / 16x8x16). True on M6+ (Apple11+).
    fn supports_mxu_narrow_tile_sizes(&self) -> bool {
        optional_selector_value(self, obfstr!("supportsMXUNarrowTileSizes"), false)
    }

    /// Whether the GPU supports SIMD-group parallel forward progress (`yield_simdgroup`, `atomic_wait`).
    /// True on M6+ (Apple11+).
    fn supports_simdgroup_parallel_forward_progress(&self) -> bool {
        optional_selector_value(self, obfstr!("supportsSIMDGroupParallelForwardProgress"), false)
    }

    /// Whether the GPU supports placement sparse resources.
    fn supports_placement_sparse_resources(&self) -> bool {
        optional_selector_value(self, obfstr!("supportsPlacementSparse"), false)
    }

    fn available_memory(&self) -> usize {
        let allocated = self.current_allocated_size();
        let limit = self.recommended_max_working_set_size() as usize;
        #[cfg(all(not(target_os = "macos"), target_abi = ""))]
        let limit =
            limit.min(allocated + unsafe { os_proc_available_memory() }.saturating_sub(UNTRACKED_MEMORY_RESERVE));
        limit.saturating_sub(allocated)
    }

    fn ensure_memory_available(
        &self,
        requested: usize,
    ) -> Result<(), MetalError> {
        let available = self.available_memory();
        if requested > available {
            return Err(MetalError::OutOfMemory {
                requested,
                available,
            });
        }
        Ok(())
    }
}

impl DeviceExt for ProtocolObject<dyn MTLDevice> {}
