use std::path::{Path, PathBuf};

const LEGACY_BUNDLE_NAME: &str = "Mirai.app";
const BUNDLE_NAME: &str = "Uzu.app";
const CASKROOM: &str = "/opt/homebrew/Caskroom";

// Homebrew removes whatever is at the path it recorded, so only it may move the bundle.
fn cask_installed(caskroom: &Path) -> bool {
    ["mirai", "uzu"].iter().any(|cask| caskroom.join(cask).exists())
}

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
    if cask_installed(Path::new(CASKROOM)) {
        return;
    }
    // Its entry is matched by this path, so it goes before the move.
    if let Err(error) = crate::system_ui::remove_legacy_autostart() {
        crate::logger::warn("autostart:cleanup", Some(serde_json::json!({ "error": error.to_string() })));
    }
    let target = bundle.with_file_name(BUNDLE_NAME);
    // Fails when Uzu.app already holds something, which is then left alone.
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

    #[test]
    fn an_install_recorded_by_homebrew_stays_in_place() {
        let caskroom = std::env::temp_dir().join(format!("uzu-legacy-bundle-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&caskroom);
        std::fs::create_dir_all(&caskroom).unwrap();
        assert!(!cask_installed(&caskroom));
        std::fs::create_dir(caskroom.join("mirai")).unwrap();
        assert!(cask_installed(&caskroom));
    }
}
