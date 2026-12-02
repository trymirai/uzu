use std::path::PathBuf;

pub fn default_base_path() -> Option<PathBuf> {
    home_path().map(|path| path.join(".cache").join("mirai"))
}

#[allow(unreachable_code)]
fn home_path() -> Option<PathBuf> {
    #[cfg(all(target_os = "ios", not(target_abi = "macabi")))]
    {
        use objc2::rc::autoreleasepool;
        use objc2_foundation::{NSFileManager, NSSearchPathDirectory, NSSearchPathDomainMask};

        let path = autoreleasepool(|_| {
            let file_manager = NSFileManager::defaultManager();
            let urls = file_manager.URLsForDirectory_inDomains(
                NSSearchPathDirectory::CachesDirectory,
                NSSearchPathDomainMask::UserDomainMask,
            );
            urls.firstObject().and_then(|url| url.path().map(|path| PathBuf::from(path.to_string())))
        });
        return path;
    }
    #[cfg(target_vendor = "apple")]
    {
        use objc2_foundation::NSHomeDirectory;

        let path = NSHomeDirectory();
        return Some(PathBuf::from(path.to_string()));
    }
    #[cfg(target_os = "android")]
    return crate::android::home_path();
    #[cfg(not(target_family = "wasm"))]
    return dirs::home_dir();

    #[cfg(target_family = "wasm")]
    Some(PathBuf::from("/"))
}
