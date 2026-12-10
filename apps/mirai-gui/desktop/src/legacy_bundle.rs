use std::path::{Path, PathBuf};

const LEGACY_BUNDLE_NAME: &str = "Mirai.app";
const BUNDLE_NAME: &str = "Uzu.app";

fn legacy_bundle_of(executable: &Path) -> Option<PathBuf> {
    let macos = executable.parent()?;
    let bundle = macos.parent()?.parent()?;
    (macos.ends_with("Contents/MacOS") && bundle.file_name()? == LEGACY_BUNDLE_NAME).then(|| bundle.to_path_buf())
}

// Renames an updated install from Mirai.app to Uzu.app.
pub fn leave() {
    let Ok(executable) = std::env::current_exe().and_then(|path| path.canonicalize()) else {
        return;
    };
    let Some(bundle) = legacy_bundle_of(&executable) else {
        return;
    };
    let target = bundle.with_file_name(BUNDLE_NAME);
    // An existing Uzu.app is never replaced.
    if let Err(error) = std::fs::rename(&bundle, &target) {
        // Another instance moved it first.
        if !bundle.exists() && target.exists() {
            std::process::exit(0);
        }
        crate::logger::warn("bundle:rename", Some(serde_json::json!({ "error": error.to_string() })));
        return;
    }
    let relaunch = std::process::Command::new("/usr/bin/open")
        .arg("-n")
        .arg(&target)
        .arg("--args")
        .args(std::env::args_os().skip(1))
        .output();
    match relaunch {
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
    if let Err(error) = std::fs::rename(&target, &bundle) {
        crate::logger::error("bundle:rename-back", Some(serde_json::json!({ "error": error.to_string() })));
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
