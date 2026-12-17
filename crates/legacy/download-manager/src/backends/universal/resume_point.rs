//! How much of a partial file can be trusted.
//!
//! Written bytes reach the disk some time after the write returns, so after a power loss a file
//! can be as long as it was and hold something else near its end. A transfer therefore records
//! how far it has flushed its partial file, and resumes from there and not from the file's length.
//! The record sits next to the partial file and is only ever written after the flush it reports.

use std::{
    io,
    path::{Path, PathBuf},
};

use kiban::fs::asyn as fs;

fn record_path(artifact: &Path) -> PathBuf {
    PathBuf::from(format!("{}.synced", artifact.display()))
}

/// The length of the start of `artifact` that is known to have reached the disk.
pub async fn read(artifact: &Path) -> u64 {
    let recorded = fs::read_to_string(record_path(artifact)).await.ok().and_then(|record| record.trim().parse().ok());
    match (recorded, fs::file_length(artifact).await) {
        (Some(recorded), Ok(length)) if recorded <= length => recorded,
        _ => 0,
    }
}

/// Records that the first `length` bytes of `artifact` have reached the disk.
pub async fn commit(
    artifact: &Path,
    length: u64,
) -> io::Result<()> {
    let record = record_path(artifact);
    let temporary = PathBuf::from(format!("{}.tmp", record.display()));
    if_present(fs::remove_file(&temporary).await)?;
    fs::write_with_sync_all(&temporary, length.to_string()).await?;
    fs::rename(&temporary, &record).await
}

/// Makes sure nothing is recorded, and stays so through a power loss. An artifact is written
/// from its start again only after this: a record that came back would vouch for the new content.
pub async fn reset(artifact: &Path) -> io::Result<()> {
    if_present(fs::remove_file(record_path(artifact)).await)?;
    match artifact.parent() {
        Some(directory) => fs::sync_dir(directory).await,
        None => Ok(()),
    }
}

/// Removes the record together with an artifact that is being removed.
pub async fn remove(artifact: &Path) -> io::Result<()> {
    if_present(fs::remove_file(record_path(artifact)).await)
}

fn if_present(result: io::Result<()>) -> io::Result<()> {
    match result {
        Err(error) if error.kind() != io::ErrorKind::NotFound => Err(error),
        _ => Ok(()),
    }
}
