use std::{collections::BTreeSet, io};

use kiban::fs::asyn as fs;
use serde::{Deserialize, Serialize};

use super::{
    layout::Layout,
    manifest::{Manifest, ManifestFile},
};

/// What a checkout directory holds: the commit it is being brought to, and the files of that
/// commit that are in place. Everything else in the directory is debris.
///
/// A file is recorded only after its content has reached the disk, and the record is only
/// replaced whole, so it can be read at any time without the checkout's lock.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Record {
    #[serde(flatten)]
    pub manifest: Manifest,
    pub downloaded: BTreeSet<String>,
}

impl Record {
    /// The record of a checkout that moves to `manifest`, keeping the files of `previous` that
    /// the new commit has unchanged.
    pub fn retargeted(
        manifest: Manifest,
        previous: Option<&Record>,
    ) -> Self {
        let downloaded = manifest
            .files
            .iter()
            .filter(|file| previous.is_some_and(|previous| previous.holds(file)))
            .map(|file| file.path.clone())
            .collect();
        Self {
            manifest,
            downloaded,
        }
    }

    pub fn is_complete(&self) -> bool {
        self.missing().next().is_none()
    }

    pub fn missing(&self) -> impl Iterator<Item = &ManifestFile> {
        self.manifest.files.iter().filter(|file| !self.downloaded.contains(&file.path))
    }

    pub fn downloaded_bytes(&self) -> u64 {
        self.manifest.files.iter().filter(|file| self.downloaded.contains(&file.path)).map(|file| file.size).sum()
    }

    fn holds(
        &self,
        file: &ManifestFile,
    ) -> bool {
        self.downloaded.contains(&file.path) && self.manifest.files.contains(file)
    }

    /// The record of the checkout at `layout`. A checkout without a readable record holds nothing.
    ///
    /// A recorded file counts only while it is there at its size: the record may have reached the
    /// disk when the file's place in the directory did not, and a person may have removed the file.
    pub async fn read(layout: &Layout) -> Option<Self> {
        let mut record = Self::read_as_written(layout).await?;
        for file in &record.manifest.files {
            if record.downloaded.contains(&file.path)
                && fs::file_length(layout.file(&file.path)).await.ok() != Some(file.size)
            {
                record.downloaded.remove(&file.path);
            }
        }
        Some(record)
    }

    /// The record of the checkout at `layout` as it was written, whatever has become of the
    /// files it says have arrived.
    pub async fn read_as_written(layout: &Layout) -> Option<Self> {
        let contents = match fs::read(&layout.record).await {
            Ok(contents) => contents,
            Err(error) if error.kind() == io::ErrorKind::NotFound => return None,
            Err(error) => {
                tracing::warn!(%error, path = %layout.record.display(), "unable to read checkout record");
                return None;
            },
        };
        serde_json::from_slice(&contents)
            .inspect_err(|error| tracing::warn!(%error, path = %layout.record.display(), "invalid checkout record"))
            .ok()
    }

    /// Replaces the record of the checkout at `layout` in one step, and returns once the new one
    /// would survive a power loss: the checkout must never change under a record that came back.
    /// The caller holds the checkout's exclusive lock.
    pub async fn write(
        &self,
        layout: &Layout,
    ) -> io::Result<()> {
        let temporary = layout.record.with_extension("json.tmp");
        match fs::remove_file(&temporary).await {
            Err(error) if error.kind() != io::ErrorKind::NotFound => return Err(error),
            _ => {},
        }
        fs::write_with_sync_all(&temporary, serde_json::to_vec_pretty(self).map_err(io::Error::other)?).await?;
        fs::rename(&temporary, &layout.record).await?;
        layout.sync().await
    }
}
