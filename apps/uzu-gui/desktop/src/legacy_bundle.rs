use std::path::{Path, PathBuf};

const LEGACY_BUNDLE_NAME: &str = "Mirai.app";
const BUNDLE_NAME: &str = "Uzu.app";
const CASKROOM: &str = "/opt/homebrew/Caskroom";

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
    // Homebrew deletes whatever is at the path it installed to.
    if ["mirai", "uzu"].iter().any(|cask| Path::new(CASKROOM).join(cask).exists()) {
        return;
    }
    // The entry is matched by the current path.
    if let Err(error) = crate::system_ui::remove_legacy_autostart() {
        crate::logger::warn("autostart:cleanup", Some(serde_json::json!({ "error": error.to_string() })));
    }
    let target = bundle.with_file_name(BUNDLE_NAME);
    // Fails if Uzu.app already exists.
    if let Err(error) = std::fs::rename(&bundle, &target) {
        crate::logger::warn("bundle:rename", Some(serde_json::json!({ "error": error.to_string() })));
        return;
    }
    let relaunch = std::process::Command::new("/usr/bin/open")
        .arg("-n")
        .arg(&target)
        .arg("--args")
        .args(std::env::args_os().skip(1))
        .status();
    if relaunch.as_ref().is_ok_and(|status| status.success()) {
        crate::logger::info("bundle:moved", Some(serde_json::json!({ "to": target })));
        std::process::exit(0);
    }
    crate::logger::warn("bundle:relaunch", Some(serde_json::json!({ "result": format!("{relaunch:?}") })));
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
