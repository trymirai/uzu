use std::path::{Path, PathBuf};

use super::hash::ContentHash;

const RESERVED_SUFFIXES: [&str; 3] = [".json", ".lock", ".partial"];

/// Where one repository lives in the models directory.
#[derive(Debug, Clone)]
pub struct Layout {
    pub checkout: PathBuf,
    pub record: PathBuf,
    pub lock: PathBuf,
    pub partial: PathBuf,
}

impl Layout {
    /// `None` when the repository identifier cannot be turned into a directory name.
    pub fn new(
        models_path: &Path,
        repository: &str,
    ) -> Option<Self> {
        let segments = repository.split('/').collect::<Vec<_>>();
        let valid = segments.len() <= 2
            && segments.iter().all(|segment| {
                !segment.is_empty()
                    && !segment.starts_with('.')
                    // `--` stands for `/`, so a segment containing it would make two repositories collide.
                    && !segment.contains("--")
                    && segment.bytes().all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.'))
            })
            && !RESERVED_SUFFIXES.iter().any(|suffix| repository.ends_with(suffix));
        if !valid {
            return None;
        }
        let name = segments.join("--");
        Some(Self {
            checkout: models_path.join(&name),
            record: models_path.join(format!("{name}.json")),
            lock: models_path.join(format!("{name}.lock")),
            partial: models_path.join(format!("{name}.partial")),
        })
    }

    /// Returns once changes to which of the repository's four entries exist would survive a power loss.
    pub async fn sync(&self) -> std::io::Result<()> {
        match self.record.parent() {
            Some(models_path) => kiban::fs::asyn::sync_dir(models_path).await,
            None => Ok(()),
        }
    }

    /// Where a file of the repository belongs in the checkout.
    pub fn file(
        &self,
        path: &str,
    ) -> PathBuf {
        path.split('/').fold(self.checkout.clone(), |directory, segment| directory.join(segment))
    }

    /// Where a file with this content is kept while it downloads.
    pub fn partial_file(
        &self,
        hash: &ContentHash,
    ) -> PathBuf {
        self.partial.join(hash.hex())
    }
}

/// Whether a path listed by the hub stays inside the checkout on every platform.
pub fn is_checkout_path(path: &str) -> bool {
    !path.contains(['\\', ':', '\0']) && path.split('/').all(|segment| !matches!(segment, "" | "." | ".."))
}
