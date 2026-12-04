use std::path::PathBuf;

pub fn default_base_path() -> Option<PathBuf> {
    #[cfg(all(target_os = "ios", not(target_abi = "macabi")))]
    {
        return ios_app_support_mirai_path();
    }
    #[allow(unreachable_code)]
    home_path().map(|path| path.join(".cache").join("mirai"))
}

#[cfg(all(target_os = "ios", not(target_abi = "macabi")))]
fn ios_app_support_mirai_path() -> Option<PathBuf> {
    use objc2::rc::{Retained, autoreleasepool};
    use objc2_foundation::{
        NSFileManager, NSNumber, NSSearchPathDirectory, NSSearchPathDomainMask, NSString, NSURL,
        NSURLIsExcludedFromBackupKey,
    };

    let mirai_dir = autoreleasepool(|_| {
        let file_manager = NSFileManager::defaultManager();
        let urls = file_manager.URLsForDirectory_inDomains(
            NSSearchPathDirectory::ApplicationSupportDirectory,
            NSSearchPathDomainMask::UserDomainMask,
        );
        urls.firstObject().and_then(|url| url.path().map(|path| PathBuf::from(path.to_string()).join("mirai")))
    })?;

    if let Err(error) = std::fs::create_dir_all(&mirai_dir) {
        tracing::warn!(?error, path = %mirai_dir.display(), "failed to create iOS mirai support directory");
        return Some(mirai_dir);
    }

    autoreleasepool(|_| {
        let path_str = NSString::from_str(&mirai_dir.to_string_lossy());
        let url = NSURL::fileURLWithPath_isDirectory(&path_str, true);
        let excluded = Retained::into_super(Retained::into_super(Retained::into_super(NSNumber::numberWithBool(true))));
        // SAFETY: `NSURLIsExcludedFromBackupKey` expects an `NSNumber` boolean value.
        if let Err(error) = unsafe { url.setResourceValue_forKey_error(Some(&*excluded), NSURLIsExcludedFromBackupKey) }
        {
            tracing::warn!(?error, path = %mirai_dir.display(), "failed to exclude iOS mirai directory from backup");
        }
    });

    Some(mirai_dir)
}

#[allow(unreachable_code)]
fn home_path() -> Option<PathBuf> {
    #[cfg(target_vendor = "apple")]
    {
        use objc2_foundation::NSHomeDirectory;

        let path = NSHomeDirectory();
        return Some(PathBuf::from(path.to_string()));
    }
    #[cfg(not(target_family = "wasm"))]
    return dirs::home_dir();

    #[cfg(target_family = "wasm")]
    Some(PathBuf::from("/"))
}
