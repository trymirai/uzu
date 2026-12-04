use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::{
    error::{AppCoreError, AppCoreResult},
    paths::APP_BUNDLE_IDENTIFIER,
};

pub const WRAPPER_PATH: &str = "/usr/local/bin/mirai";
pub const WRAPPER_MARKER: &str = "# mirai-cli-wrapper";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum CliInstallStatus {
    Installed,
    Foreign,
    Missing,
    Unavailable,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum CliInstallOutcome {
    Installed,
    AlreadyInstalled,
    Cancelled,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WrapperState {
    Current,
    Missing,
    Foreign,
}

pub fn wrapper_script() -> String {
    format!(
        r#"#!/bin/bash
{WRAPPER_MARKER}
set -euo pipefail

APP_CANDIDATES=(
  "/Applications/Uzu.app"
  "/Applications/Mirai.app"
)
FOUND_APP="$(/usr/bin/mdfind "kMDItemCFBundleIdentifier == '{APP_BUNDLE_IDENTIFIER}'" | /usr/bin/grep -m1 -E '\.app$' || true)"
if [ -n "${{FOUND_APP}}" ]; then
  APP_CANDIDATES+=("${{FOUND_APP}}")
fi

for APP_PATH in "${{APP_CANDIDATES[@]}}"; do
  [ -d "${{APP_PATH}}" ] || continue
  CLI="${{APP_PATH}}/Contents/Resources/bin/mirai"
  if [ -x "${{CLI}}" ]; then
    exec "${{CLI}}" "$@"
  fi
  CLI="$(/usr/bin/find "${{APP_PATH}}/Contents" -type f -name 'mirai' -perm -111 -print -quit 2>/dev/null || true)"
  if [ -n "${{CLI}}" ]; then
    exec "${{CLI}}" "$@"
  fi
done

echo "mirai: Uzu CLI not found. Please reinstall Uzu." 1>&2
exit 1
"#
    )
}

pub fn wrapper_state_at(path: &Path) -> WrapperState {
    match std::fs::read(path) {
        Ok(bytes) if String::from_utf8_lossy(&bytes).contains(WRAPPER_MARKER) => WrapperState::Current,
        Ok(_) => WrapperState::Foreign,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound && std::fs::symlink_metadata(path).is_err() => {
            WrapperState::Missing
        },
        Err(_) => WrapperState::Foreign,
    }
}

pub fn cli_status(bundled_cli_available: bool) -> CliInstallStatus {
    if !cfg!(target_os = "macos") || !bundled_cli_available {
        return CliInstallStatus::Unavailable;
    }
    match wrapper_state_at(Path::new(WRAPPER_PATH)) {
        WrapperState::Current => CliInstallStatus::Installed,
        WrapperState::Foreign => CliInstallStatus::Foreign,
        WrapperState::Missing => CliInstallStatus::Missing,
    }
}

pub fn install_cli(bundled_cli_available: bool) -> AppCoreResult<CliInstallOutcome> {
    if !cfg!(target_os = "macos") || !bundled_cli_available {
        return Err(AppCoreError::Authorization("CLI install is unavailable in this build".to_string()));
    }
    match wrapper_state_at(Path::new(WRAPPER_PATH)) {
        WrapperState::Current => Ok(CliInstallOutcome::AlreadyInstalled),
        WrapperState::Foreign => {
            Err(AppCoreError::Authorization(format!("{WRAPPER_PATH} is occupied by a binary Uzu didn't install")))
        },
        WrapperState::Missing => install_macos_wrapper(),
    }
}

#[cfg(target_os = "macos")]
fn install_macos_wrapper() -> AppCoreResult<CliInstallOutcome> {
    let tmp = std::env::temp_dir().join(format!("mirai-cli-wrapper-{}.sh", uuid::Uuid::new_v4()));
    std::fs::write(&tmp, wrapper_script())?;
    let escaped = tmp.display().to_string().replace('\'', "'\\''");
    let script = format!(
        "do shell script \"mkdir -p /usr/local/bin && /usr/bin/install -m 755 '{escaped}' '{WRAPPER_PATH}'\" with administrator privileges"
    );
    let output = std::process::Command::new("/usr/bin/osascript").args(["-e", &script]).output();
    let _ = std::fs::remove_file(&tmp);
    let output = output?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        if stderr.contains("-128") || stderr.to_ascii_lowercase().contains("cancel") {
            return Ok(CliInstallOutcome::Cancelled);
        }
        return Err(AppCoreError::Authorization(stderr.trim().to_string()));
    }
    if wrapper_state_at(Path::new(WRAPPER_PATH)) != WrapperState::Current {
        return Err(AppCoreError::Authorization("install command did not produce the wrapper".to_string()));
    }
    Ok(CliInstallOutcome::Installed)
}

#[cfg(not(target_os = "macos"))]
fn install_macos_wrapper() -> AppCoreResult<CliInstallOutcome> {
    Err(AppCoreError::Authorization("CLI wrapper installation is only supported on macOS".to_string()))
}

#[cfg(test)]
mod tests {
    use crate::cli_installer::{WRAPPER_MARKER, WrapperState, wrapper_state_at};

    #[test]
    fn missing_and_marker_detection_matches_expected_states() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("mirai");
        assert_eq!(wrapper_state_at(&path), WrapperState::Missing);
        std::fs::write(&path, format!("#!/bin/sh\n{WRAPPER_MARKER}\n")).unwrap();
        assert_eq!(wrapper_state_at(&path), WrapperState::Current);
        std::fs::write(&path, b"#!/bin/sh\necho foreign\n").unwrap();
        assert_eq!(wrapper_state_at(&path), WrapperState::Foreign);
        std::fs::write(&path, [0xcf, 0xfa, 0xed, 0xfe, 0xff, 0x00, 0xfe, 0x80]).unwrap();
        assert_eq!(wrapper_state_at(&path), WrapperState::Foreign);
    }
}
