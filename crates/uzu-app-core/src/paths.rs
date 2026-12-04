use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::error::{AppCoreError, AppCoreResult};

pub const APP_DISPLAY_NAME: &str = "Uzu";
pub const APP_BUNDLE_IDENTIFIER: &str = "com.mirai.tech.chat";
pub const STORAGE_FOLDER_NAME: &str = "mirai";

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AppPathOverrides {
    pub cache_dir: Option<PathBuf>,
    pub data_dir: Option<PathBuf>,
    pub local_model_dir: Option<PathBuf>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AppPaths {
    pub cache_dir: PathBuf,
    pub pipeline_cache_dir: PathBuf,
    pub data_dir: PathBuf,
    pub legacy_chats_dir: PathBuf,
    pub conversations_dir: PathBuf,
    pub attachments_dir: PathBuf,
    pub migration_marker_path: PathBuf,
    pub settings_path: PathBuf,
    pub readiness_path: PathBuf,
    pub log_path: PathBuf,
    pub rotated_log_path: PathBuf,
    pub local_model_dir: Option<PathBuf>,
}

impl AppPaths {
    pub fn resolve(overrides: AppPathOverrides) -> AppCoreResult<Self> {
        let cache_dir = match overrides.cache_dir {
            Some(dir) => dir,
            None => default_cache_dir()?,
        };
        let data_dir = match overrides.data_dir {
            Some(dir) => dir,
            None => default_data_dir()?,
        };
        Ok(Self::from_roots(cache_dir, data_dir, overrides.local_model_dir))
    }

    pub fn from_roots(
        cache_dir: PathBuf,
        data_dir: PathBuf,
        local_model_dir: Option<PathBuf>,
    ) -> Self {
        let legacy_chats_dir = data_dir.join("chats");
        Self {
            pipeline_cache_dir: cache_dir.join("pipelines"),
            cache_dir,
            conversations_dir: data_dir.join("conversations"),
            attachments_dir: data_dir.join("attachments"),
            migration_marker_path: data_dir.join(".migrated-v1"),
            settings_path: data_dir.join("settings.json"),
            readiness_path: data_dir.join("model-readiness.json"),
            log_path: data_dir.join("mirai.log"),
            rotated_log_path: data_dir.join("mirai.log.1"),
            legacy_chats_dir,
            data_dir,
            local_model_dir,
        }
    }

    pub fn legacy_global_instructions_path(&self) -> PathBuf {
        self.legacy_chats_dir.join("global-instructions.txt")
    }

    pub fn ensure_directories(&self) -> AppCoreResult<()> {
        std::fs::create_dir_all(&self.cache_dir)?;
        std::fs::create_dir_all(&self.pipeline_cache_dir)?;
        std::fs::create_dir_all(&self.data_dir)?;
        std::fs::create_dir_all(&self.conversations_dir)?;
        std::fs::create_dir_all(&self.attachments_dir)?;
        Ok(())
    }
}

pub fn write_atomic(
    path: &Path,
    bytes: &[u8],
) -> AppCoreResult<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let tmp = path.with_file_name(format!(
        ".{}.{}.tmp",
        path.file_name().and_then(|name| name.to_str()).unwrap_or("file"),
        uuid::Uuid::new_v4()
    ));
    let write_res = std::fs::write(&tmp, bytes);
    if let Err(err) = write_res {
        let _ = std::fs::remove_file(&tmp);
        return Err(err.into());
    }
    #[cfg(windows)]
    if path.exists() {
        // Windows `rename` can fail on read-only targets or cross-handle races; clean up nicely.
        let _ = std::fs::rename(&tmp, path).or_else(|_| {
            let _ = std::fs::remove_file(path);
            std::fs::rename(&tmp, path)
        });
        if tmp.exists() {
            let _ = std::fs::remove_file(&tmp);
            return Err(AppCoreError::Io(std::io::Error::other(format!(
                "failed to replace `{}` atomically",
                path.display()
            ))));
        }
        return Ok(());
    }
    if let Err(err) = std::fs::rename(&tmp, path) {
        let _ = std::fs::remove_file(&tmp);
        return Err(err.into());
    }
    Ok(())
}

fn default_cache_dir() -> AppCoreResult<PathBuf> {
    if let Some(path) = uzu::storage::default_base_path() {
        return Ok(path);
    }
    #[cfg(not(target_family = "wasm"))]
    if let Some(cache) = dirs::cache_dir() {
        return Ok(cache.join(STORAGE_FOLDER_NAME));
    }
    Err(AppCoreError::MissingDirectory {
        kind: "cache",
    })
}

fn default_data_dir() -> AppCoreResult<PathBuf> {
    #[cfg(all(target_os = "ios", not(target_abi = "macabi")))]
    {
        return uzu::storage::default_base_path().ok_or(AppCoreError::MissingDirectory {
            kind: "iOS application support",
        });
    }
    #[cfg(not(all(target_os = "ios", not(target_abi = "macabi"))))]
    {
        dirs::data_dir().map(|base| base.join(STORAGE_FOLDER_NAME)).ok_or(AppCoreError::MissingDirectory {
            kind: "data",
        })
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use crate::paths::{AppPaths, write_atomic};

    #[test]
    fn from_roots_preserves_mirai_folder_layout() {
        let paths = AppPaths::from_roots(PathBuf::from("/tmp/cache"), PathBuf::from("/tmp/data"), None);
        assert_eq!(paths.cache_dir, PathBuf::from("/tmp/cache"));
        assert_eq!(paths.pipeline_cache_dir, PathBuf::from("/tmp/cache/pipelines"));
        assert_eq!(paths.conversations_dir, PathBuf::from("/tmp/data/conversations"));
        assert_eq!(paths.attachments_dir, PathBuf::from("/tmp/data/attachments"));
        assert_eq!(paths.legacy_chats_dir, PathBuf::from("/tmp/data/chats"));
        assert_eq!(paths.settings_path, PathBuf::from("/tmp/data/settings.json"));
        assert_eq!(paths.log_path, PathBuf::from("/tmp/data/mirai.log"));
    }

    #[test]
    fn write_atomic_overwrites_existing_file_cleanly() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("nested").join("settings.json");
        write_atomic(&file, br#"{"a":1}"#).unwrap();
        assert_eq!(std::fs::read_to_string(&file).unwrap(), r#"{"a":1}"#);
        write_atomic(&file, br#"{"b":2}"#).unwrap();
        assert_eq!(std::fs::read_to_string(&file).unwrap(), r#"{"b":2}"#);
    }
}
