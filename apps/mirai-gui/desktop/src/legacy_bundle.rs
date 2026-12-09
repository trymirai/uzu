use std::path::{Path, PathBuf};

const LEGACY_BUNDLE_NAME: &str = "Mirai.app";
const BUNDLE_NAME: &str = "Uzu.app";

fn legacy_bundle_of(executable: &Path) -> Option<PathBuf> {
    let macos = executable.parent()?;
    let bundle = macos.parent()?.parent()?;
    (macos.ends_with("Contents/MacOS") && bundle.file_name()? == LEGACY_BUNDLE_NAME).then(|| bundle.to_path_buf())
}

/// The updater replaces the bundle in place, so an install that began as `Mirai.app` keeps that
/// folder name, which another app also installs under. Renames the folder to `Uzu.app`,
/// relaunches from there and exits. If that fails the app keeps running from `Mirai.app` (shown
/// as "Uzu" through `CFBundleDisplayName`) and tries again on the next launch.
/// Can be deleted together with the `CFBundleDisplayName` override once no install older than the
/// rename can still update.
pub fn leave() {
    let Ok(executable) = std::env::current_exe().and_then(|path| path.canonicalize()) else {
        return;
    };
    let Some(bundle) = legacy_bundle_of(&executable) else {
        return;
    };
    let target = bundle.with_file_name(BUNDLE_NAME);
    // rename(2) refuses a target that is not an empty directory, so an existing Uzu.app is never replaced.
    if let Err(error) = std::fs::rename(&bundle, &target) {
        // Another instance started from Mirai.app moved it first.
        if !bundle.exists() && target.exists() {
            std::process::exit(0);
        }
        crate::logger::warn("bundle:rename", Some(serde_json::json!({ "error": error.to_string() })));
        return;
    }
    // Through LaunchServices, as Tauri's restart does; -n because this instance is still running
    // under the same bundle id.
    let relaunch = std::process::Command::new("/usr/bin/open")
        .arg("-n")
        .arg(&target)
        .arg("--args")
        .args(std::env::args_os().skip(1))
        .output();
    match relaunch {
        // A zero exit only means LaunchServices accepted the launch, not that the new process
        // survived its start; the bundle stays at Uzu.app either way.
        Ok(output) if output.status.success() => {
            crate::logger::info("bundle:moved", Some(serde_json::json!({ "to": target })));
            std::process::exit(0)
        },
        Ok(output) => crate::logger::warn(
            "bundle:relaunch",
            Some(serde_json::json!({ "error": String::from_utf8_lossy(&output.stderr).trim() })),
        ),
        Err(error) => crate::logger::warn("bundle:relaunch", Some(serde_json::json!({ "error": error.to_string() }))),
    }
    // LaunchServices refused the launch: put the bundle back where this process was started from.
    if let Err(error) = std::fs::rename(&target, &bundle) {
        crate::logger::error("bundle:rename-back", Some(serde_json::json!({ "error": error.to_string() })));
        // This process's bundle is gone; a manual launch from Uzu.app starts clean.
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_bundle_named_like_the_old_release_is_legacy() {
        let bundle = |path: &str| legacy_bundle_of(Path::new(path));
        assert_eq!(bundle("/Applications/Mirai.app/Contents/MacOS/uzu"), Some("/Applications/Mirai.app".into()));
        assert_eq!(bundle("/Applications/Uzu.app/Contents/MacOS/uzu"), None);
        assert_eq!(bundle("/Applications/Mirai Dev.app/Contents/MacOS/uzu"), None);
        assert_eq!(bundle("/Applications/Mirai 2.app/Contents/MacOS/uzu"), None);
        assert_eq!(bundle("/work/Mirai.app/target/release/uzu"), None);
        assert_eq!(bundle("/uzu"), None);
    }
}
