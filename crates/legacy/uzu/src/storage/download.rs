use std::{
    collections::HashSet,
    io,
    path::{Path, PathBuf},
};

use download_manager::{DownloadPhase as TransferPhase, DownloadTaskRequest};
use futures::StreamExt;
use kiban::fs::{FileLock, FileLockMode, asyn as fs};
use tokio_util::sync::CancellationToken;

use super::{
    DownloadPhase, DownloadState, StorageError, entry::Entry, layout::Layout, manifest::ManifestFile, record::Record,
    storage::Shared,
};

/// Brings the checkout to the entry's commit.
///
/// Once this holds the checkout's lock, the record is moved to the new commit before any file is
/// touched. From then on the previous commit is gone and an interruption at any point, a power
/// loss included, leaves a checkout that the next attempt continues from. Files the two commits
/// share stay where they are.
pub async fn download(
    shared: &Shared,
    entry: &Entry,
    cancel: &CancellationToken,
) -> Result<(), StorageError> {
    let layout = &entry.layout;
    let existing = Record::read(layout).await;
    if existing.as_ref().is_some_and(|record| record.manifest.commit == entry.revision.commit && record.is_complete()) {
        return Ok(());
    }
    let manifest = shared.manifest(&entry.revision, existing.as_ref()).await?;
    let total_bytes = manifest.total_bytes();
    let downloading = |downloaded_bytes: u64| DownloadState {
        total_bytes: Some(total_bytes as i64),
        downloaded_bytes: downloaded_bytes as i64,
        phase: DownloadPhase::Downloading {},
    };

    let _lock = lock_exclusive(entry, cancel).await?;
    let mut record = Record::retargeted((*manifest).clone(), Record::read(layout).await.as_ref());
    record.write(layout).await?;
    sweep(layout, &record).await?;
    entry.publish(downloading(record.downloaded_bytes()));

    for file in record.missing().cloned().collect::<Vec<_>>() {
        let downloaded_bytes = record.downloaded_bytes();
        fetch(shared, entry, &file, cancel, |file_bytes| entry.publish(downloading(downloaded_bytes + file_bytes)))
            .await?;
        record.downloaded.insert(file.path.clone());
        record.write(layout).await?;
        entry.publish(downloading(record.downloaded_bytes()));
    }
    if_present(fs::remove_dir_all(&layout.partial).await)?;
    Ok(())
}

/// Removes everything stored for the entry's repository, whichever commit it is at.
pub async fn delete(
    entry: &Entry,
    cancel: &CancellationToken,
) -> Result<(), StorageError> {
    let layout = &entry.layout;
    let _lock = lock_exclusive(entry, cancel).await?;
    // The record goes first, for good: without it the rest is debris, however far the removal gets.
    if_present(fs::remove_file(&layout.record).await)?;
    layout.sync().await?;
    if_present(fs::remove_dir_all(&layout.checkout).await)?;
    if_present(fs::remove_dir_all(&layout.partial).await)?;
    Ok(())
}

/// Waits for every other user of the checkout, in this process or another, to let go of it.
async fn lock_exclusive(
    entry: &Entry,
    cancel: &CancellationToken,
) -> Result<FileLock, StorageError> {
    let path = &entry.layout.lock;
    if let Some(lock) = FileLock::try_acquire_with(path, FileLockMode::Exclusive).await? {
        return Ok(lock);
    }
    entry.publish_phase(DownloadPhase::Waiting {});
    let lock = cancel.run_until_cancelled(FileLock::acquire(path, FileLockMode::Exclusive)).await;
    Ok(lock.ok_or(StorageError::Stopped {})??)
}

/// Removes what the record does not account for: files of another commit from the checkout, and
/// partial downloads of content that is no longer wanted.
async fn sweep(
    layout: &Layout,
    record: &Record,
) -> io::Result<()> {
    let kept_files = record.downloaded.iter().map(|path| layout.file(path)).collect::<HashSet<PathBuf>>();
    let kept_directories =
        kept_files.iter().flat_map(|file| file.ancestors().skip(1)).map(Path::to_path_buf).collect::<HashSet<_>>();
    let mut directories = vec![layout.checkout.clone()];
    while let Some(directory) = directories.pop() {
        for path in if_present(fs::read_dir(&directory).await)?.unwrap_or_default() {
            // Links are removed as entries of the checkout, never followed out of it.
            if !fs::is_dir_no_follow(&path).await {
                if !kept_files.contains(&path) {
                    fs::remove_file(&path).await?;
                }
            } else if kept_directories.contains(&path) {
                directories.push(path);
            } else {
                fs::remove_dir_all(&path).await?;
            }
        }
    }

    let wanted = record.missing().map(|file| file.hash.hex()).collect::<HashSet<_>>();
    for path in if_present(fs::read_dir(&layout.partial).await)?.unwrap_or_default() {
        // A transfer keeps its bookkeeping next to the file, named `<hash>.<kind>`.
        let hash = path.file_name().and_then(|name| name.to_str()).and_then(|name| name.split('.').next());
        if hash.is_some_and(|hash| wanted.contains(hash)) {
            continue;
        }
        if fs::is_dir_no_follow(&path).await {
            fs::remove_dir_all(&path).await?;
        } else {
            fs::remove_file(&path).await?;
        }
    }
    Ok(())
}

/// Downloads one file next to the checkout and moves it into place.
///
/// The transfer gives a file its name in the partial directory only once all of it has reached
/// the disk, so a file found under that name, by this run or a later one, is whole.
async fn fetch(
    shared: &Shared,
    entry: &Entry,
    file: &ManifestFile,
    cancel: &CancellationToken,
    on_progress: impl Fn(u64),
) -> Result<(), StorageError> {
    let failed = |reason: &str| StorageError::DownloadFailed {
        message: format!("{}: {reason}", file.path),
    };
    let partial = entry.layout.partial_file(&file.hash);
    let request = DownloadTaskRequest::file()
        .destination(&partial)
        .source_url(shared.hub.file_url(&entry.revision.repository, &entry.revision.commit, &file.path))
        .maybe_bearer_token(shared.hub.token().cloned())
        .expected_bytes(file.size)
        .build();
    let transfer = shared.transfers.download_task(request).await?;
    let mut changes = transfer.progress();
    let mut state = transfer.state();
    let mut requested = false;
    loop {
        on_progress(state.downloaded_bytes.max(0) as u64);
        match &state.phase {
            TransferPhase::Downloaded {} => break,
            TransferPhase::Initializing {} | TransferPhase::Downloading {} => {},
            TransferPhase::NotDownloaded {} | TransferPhase::Paused {} if !requested => {
                requested = true;
                transfer.download().await?;
                state = transfer.state();
                continue;
            },
            TransferPhase::NotDownloaded {} | TransferPhase::Paused {} => return Err(failed("the transfer stopped")),
            TransferPhase::Error {
                message,
            } => return Err(failed(message)),
            TransferPhase::Locked {
                manager_id,
            } => return Err(failed(&format!("in use by download manager {manager_id}"))),
        }
        state = match cancel.run_until_cancelled(changes.next()).await {
            Some(Some(state)) => state,
            Some(None) => return Err(failed("the transfer stopped")),
            None => {
                // Pausing keeps what was fetched, for the next attempt to continue from.
                if let Err(error) = transfer.pause().await {
                    tracing::warn!(%error, file = %file.path, "unable to pause transfer");
                }
                return Err(StorageError::Stopped {});
            },
        };
    }
    drop(changes);
    drop(transfer);

    let destination = entry.layout.file(&file.path);
    if let Some(directory) = destination.parent() {
        fs::create_dir_all(directory).await?;
    }
    fs::rename(&partial, &destination).await?;
    Ok(())
}

fn if_present<T>(result: io::Result<T>) -> io::Result<Option<T>> {
    match result {
        Ok(value) => Ok(Some(value)),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(error),
    }
}
