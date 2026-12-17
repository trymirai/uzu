//! Checkouts kept in place, as an engine that keeps its own in a store has to do with them:
//! they are what engines from before there were stores downloaded, and what those of them
//! that are still run go on using. A store takes them over once and leaves them where they are.

use std::{
    io,
    path::{Path, PathBuf},
};

use kiban::fs::{FileLock, FileLockMode, asyn as fs};

use super::{
    hash::is_commit_hash,
    if_present,
    layout::{Layout, is_checkout_path},
    record::Record,
    store::Store,
};

/// Gives the store a checkout for every checkout in `models_path`, with the same files: each
/// is one file under both names, so nothing is copied and nothing in `models_path` changes,
/// except that the files can no longer be written to.
///
/// The caller is the only engine that knows of the store. Engines that do not know of it may be
/// at work in `models_path`: a checkout one of them is changing is left out.
pub async fn adopt(
    models_path: &Path,
    store: &Store,
) {
    for (name, layout) in checkouts(models_path).await {
        if let Err(error) = adopt_checkout(&name, &layout, store).await {
            tracing::warn!(%error, checkout = %layout.checkout.display(), "unable to take a model over into the store");
        }
    }
}

async fn adopt_checkout(
    name: &str,
    source: &Layout,
    store: &Store,
) -> io::Result<()> {
    let Some(_unchanging) = FileLock::try_acquire_with(&source.lock, FileLockMode::Shared).await? else {
        return Ok(());
    };
    let Some(found) = Record::read(source).await else {
        return Ok(());
    };
    // The record is about to name directories and files in the store.
    if !is_commit_hash(&found.manifest.commit) || !found.manifest.files.iter().all(|file| is_checkout_path(&file.path))
    {
        return Ok(());
    }
    if found.downloaded.is_empty() {
        return Ok(());
    }
    let layout = store.layout_named(name, &found.manifest.commit);
    if let Some(repository) = layout.record.parent() {
        fs::create_dir_all(repository).await?;
    }
    let mut record = Record::retargeted(found.manifest.clone(), Record::read(&layout).await.as_ref());
    for file in found.manifest.files.iter().filter(|file| found.downloaded.contains(&file.path)) {
        if record.downloaded.contains(&file.path) {
            continue;
        }
        let blob = layout.content_file(&file.hash);
        if !fs::is_file(&blob).await {
            if let Some(blobs) = blob.parent() {
                fs::create_dir_all(blobs).await?;
            }
            fs::hard_link(source.file(&file.path), &blob).await?;
        }
        if_present(fs::remove_file(layout.file(&file.path)).await)?;
        layout.place(file).await?;
        record.downloaded.insert(file.path.clone());
    }
    record.write(&layout).await
}

/// The checkouts that have a record in `models_path`, each with the name it goes by.
async fn checkouts(models_path: &Path) -> Vec<(String, Layout)> {
    let paths: Vec<PathBuf> = fs::read_dir(models_path).await.unwrap_or_default();
    paths
        .iter()
        .filter(|path| path.extension().is_some_and(|extension| extension == "json"))
        .filter_map(|path| Some(path.file_stem()?.to_str()?.to_string()))
        .map(|name| {
            let layout = Layout::in_place_named(models_path, &name);
            (name, layout)
        })
        .collect()
}
