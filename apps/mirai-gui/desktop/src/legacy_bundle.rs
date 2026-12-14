use std::path::{Path, PathBuf};

const LEGACY_BUNDLE_NAME: &str = "Mirai.app";
const BUNDLE_NAME: &str = "Uzu.app";
// Homebrew links the CLI by absolute path into the bundle.
const BREW_LINK: &str = "/opt/homebrew/bin/mirai";

fn path_inside(
    link: &Path,
    bundle: &Path,
) -> Option<PathBuf> {
    link.canonicalize().ok()?.strip_prefix(bundle).ok().map(Path::to_path_buf)
}

fn relink(
    link: &Path,
    to: &Path,
) {
    let relinked = std::fs::remove_file(link).and_then(|()| std::os::unix::fs::symlink(to, link));
    if let Err(error) = relinked {
        crate::logger::warn("bundle:relink", Some(serde_json::json!({ "error": error.to_string() })));
    }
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
    let target = bundle.with_file_name(BUNDLE_NAME);
    // Resolved before the rename, which breaks the link.
    let cli = path_inside(Path::new(BREW_LINK), &bundle);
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
            if let Some(cli) = cli {
                relink(Path::new(BREW_LINK), &target.join(cli));
            }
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

    fn installed(name: &str) -> (PathBuf, PathBuf) {
        let root = std::env::temp_dir().join(format!("uzu-legacy-bundle-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let cli = root.join("Mirai.app/Contents/Resources/bin/mirai");
        std::fs::create_dir_all(cli.parent().unwrap()).unwrap();
        std::fs::write(&cli, "cli").unwrap();
        let link = root.join("mirai");
        std::os::unix::fs::symlink(&cli, &link).unwrap();
        (root.join("Mirai.app").canonicalize().unwrap(), link)
    }

    #[test]
    fn the_homebrew_command_follows_the_bundle() {
        let (bundle, link) = installed("follows");
        let cli = path_inside(&link, &bundle).unwrap();
        let target = bundle.with_file_name(BUNDLE_NAME);
        std::fs::rename(&bundle, &target).unwrap();

        relink(&link, &target.join(cli));

        assert_eq!(std::fs::read_to_string(&link).unwrap(), "cli");
    }

    #[test]
    fn a_command_from_elsewhere_is_left_alone() {
        let (bundle, link) = installed("elsewhere");
        let other = link.with_file_name("other");
        std::fs::write(&other, "other").unwrap();
        std::fs::remove_file(&link).unwrap();
        std::os::unix::fs::symlink(&other, &link).unwrap();

        assert_eq!(path_inside(&link, &bundle), None);
        assert_eq!(path_inside(&other, &bundle), None);
    }
}
