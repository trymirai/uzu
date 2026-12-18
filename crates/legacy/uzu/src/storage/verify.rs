use std::io;

use kiban::fs::{FileLock, FileLockMode, asyn as fs};

use super::{StorageError, entry::Entry, layout::Layout, manifest::ManifestFile, record::Record, storage::Shared};

/// Reads every file that the record of the entry's checkout says has arrived, and compares it
/// with the size and the hash it was listed with. Files that do not match leave the checkout,
/// for a download to fetch them again; their paths are returned.
///
/// The reading shares the checkout with whoever has it loaded. Taking files out of it does not,
/// and waits for them.
pub async fn verify(
    shared: &Shared,
    entry: &Entry,
) -> Result<Vec<String>, StorageError> {
    let layout = &entry.layout;
    let corrupt = {
        let store = shared.enter_store().await?;
        let _lock = FileLock::acquire(&layout.lock, FileLockMode::Shared).await?;
        drop(store);
        // As written: a file that is there at another size is one to find, not one to pass over.
        let Some(record) = Record::read_as_written(layout).await else {
            return Ok(Vec::new());
        };
        let mut corrupt = Vec::new();
        for file in record.manifest.files.iter().filter(|file| record.downloaded.contains(&file.path)) {
            if !is_as_listed(layout, file).await? {
                corrupt.push(file.clone());
            }
        }
        corrupt
    };
    if corrupt.is_empty() {
        return Ok(Vec::new());
    }

    let _store = shared.enter_store().await?;
    let _lock = FileLock::acquire(&layout.lock, FileLockMode::Exclusive).await?;
    let Some(mut record) = Record::read_as_written(layout).await else {
        return Ok(Vec::new());
    };
    let mut discarded = Vec::new();
    for file in corrupt {
        // The checkout may have moved on while nothing held its lock.
        if !(record.downloaded.contains(&file.path) && record.manifest.files.contains(&file)) {
            continue;
        }
        // Content that other checkouts link to goes as well, or a download would link to it again.
        let _claim = match layout.content_claim(&file.hash) {
            Some(claim) => Some(FileLock::acquire(&claim, FileLockMode::Exclusive).await?),
            None => None,
        };
        layout.discard(&file).await?;
        record.downloaded.remove(&file.path);
        discarded.push(file.path);
    }
    record.write(layout).await?;
    Ok(discarded)
}

/// Whether the file is in the checkout with the content it was listed with. A file that is not
/// there at all has nothing wrong with it: it is missing, which the record's reader notices.
async fn is_as_listed(
    layout: &Layout,
    file: &ManifestFile,
) -> io::Result<bool> {
    let path = layout.file(&file.path);
    match fs::file_length(&path).await {
        Ok(size) if size == file.size => file.hash.matches(&path).await,
        Ok(_) => Ok(false),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(true),
        Err(error) => Err(error),
    }
}
