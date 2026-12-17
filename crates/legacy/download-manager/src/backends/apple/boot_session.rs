use std::{ffi::CStr, sync::OnceLock};

/// Identifies the current run of the operating system, when the system tells.
///
/// What URLSession keeps of an unfinished download lives in files it writes in its own time.
/// Those can be trusted for as long as the system that wrote them is still running; after a
/// restart, which is what a power loss ends in, they may not hold what was written.
pub fn boot_session() -> Option<&'static str> {
    static BOOT_SESSION: OnceLock<Option<String>> = OnceLock::new();
    BOOT_SESSION
        .get_or_init(|| {
            // The start time shifts when the clock is set, which only makes a session look new.
            let session = [c"kern.bootsessionuuid", c"kern.boottime"].into_iter().find_map(read);
            if session.is_none() {
                tracing::warn!("the system does not tell its boot session; interrupted downloads will start over");
            }
            session
        })
        .as_deref()
}

fn read(name: &CStr) -> Option<String> {
    let mut length = 0;
    let sized =
        unsafe { libc::sysctlbyname(name.as_ptr(), std::ptr::null_mut(), &mut length, std::ptr::null_mut(), 0) };
    if sized != 0 || length == 0 {
        return None;
    }
    let mut value = vec![0_u8; length];
    let read =
        unsafe { libc::sysctlbyname(name.as_ptr(), value.as_mut_ptr().cast(), &mut length, std::ptr::null_mut(), 0) };
    if read != 0 {
        return None;
    }
    value.truncate(length);
    Some(value.iter().map(|byte| format!("{byte:02x}")).collect())
}
