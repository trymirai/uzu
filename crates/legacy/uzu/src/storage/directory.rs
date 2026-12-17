use std::{
    io,
    path::{Path, PathBuf},
};

use kiban::fs::{FileLock, FileLockMode, asyn as fs};
use uuid::Uuid;

use super::StorageError;

/// The format of the base directory that this engine reads and writes.
///
/// A directory names its format in its `version` file. Engines from before that file existed
/// never look for it; theirs is format 0, which format 1 only adds to, so they and this engine
/// can use one directory.
pub const FORMAT_VERSION: u32 = 1;

/// A base directory in a format this engine can use, claimed for as long as this is alive.
///
/// The claim is a shared lock on `version.lock`. An engine that brings a directory to another
/// format holds that lock exclusively while it does: it has to know that no running engine
/// reads the format it replaces, or the one it has not finished.
pub struct Directory {
    path: PathBuf,
    _claim: FileLock,
}

impl Directory {
    /// Claims the directory at `path`. One that names no format is in format 0, or is yet to be
    /// used: `upgrade` brings it to this engine's format, with no other engine that knows of
    /// formats in the directory, and then the directory says so.
    pub async fn open(
        path: PathBuf,
        upgrade: impl AsyncFnOnce(&Path),
    ) -> Result<Self, StorageError> {
        let lock = path.join("version.lock");
        let version = path.join("version");
        if let Some(_alone) = FileLock::try_acquire_with(&lock, FileLockMode::Exclusive).await?
            && read_format(&version).await?.is_none()
        {
            upgrade(&path).await;
            write_format(&path, &version).await?;
        }
        let claim = FileLock::acquire(&lock, FileLockMode::Shared).await?;
        // Read under the claim: from here on the format stays what it is.
        match read_format(&version).await? {
            Some(found) if found.parse() == Ok(FORMAT_VERSION) => Ok(Self {
                path,
                _claim: claim,
            }),
            // No format, with engines in the directory that have seen one: the file was taken
            // from under them, and what they are doing is not format 0.
            found => Err(StorageError::UnsupportedFormat {
                path: path.to_string_lossy().into_owned(),
                found: found.unwrap_or_else(|| "none".to_string()),
                supported: FORMAT_VERSION,
            }),
        }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }
}

/// The format the directory names, if it names one.
async fn read_format(version: &Path) -> io::Result<Option<String>> {
    match fs::read_to_string(version).await {
        Ok(found) => Ok(Some(found.trim().to_string())),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(error),
    }
}

/// Names the format in one step, through a file no earlier attempt can have left behind.
async fn write_format(
    directory: &Path,
    version: &Path,
) -> io::Result<()> {
    let temporary = directory.join(format!("version.{}.tmp", Uuid::new_v4()));
    fs::write_with_sync_all(&temporary, FORMAT_VERSION.to_string()).await?;
    fs::rename(&temporary, version).await?;
    fs::sync_dir(directory).await
}
