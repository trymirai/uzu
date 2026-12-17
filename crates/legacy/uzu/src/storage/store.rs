use std::{
    collections::{BTreeSet, HashSet},
    io,
    path::{Path, PathBuf},
    time::Duration,
};

use kiban::{
    fs::{FileLock, FileLockMode, asyn as fs},
    time::SystemTime,
};

use super::{
    entry::Revision,
    if_present,
    layout::{CLAIM_EXTENSION, Layout},
    record::Record,
};

/// How long a checkout is kept after the last time an engine listed or loaded its model.
pub const RETENTION: Duration = Duration::from_secs(30 * 24 * 60 * 60);

/// Checkouts of any number of commits, made of links to the content they share.
///
/// - `commits/org--name/<commit>/` is a checkout, with `<commit>.json` and `<commit>.lock` next
///   to it doing what they do for a checkout that is kept in place.
/// - `blobs/<hash>` is the content of every file with that hash, in any checkout. A checkout's
///   files are hard links to it, so a checkout stays whole whatever happens to the blobs. Being
///   one file under several names, it is read-only: a write through any name would reach them all.
/// - The time a record was last modified at is the time its checkout was last used: writing the
///   record is a use, and so is whatever calls [`mark_used`](Self::mark_used).
/// - `lock` is held shared by whoever takes a lock inside the store or adds to the store, and
///   exclusive by [`prune`](Self::prune), which can therefore remove whatever nothing accounts
///   for, locks included, without asking who might be about to use it.
pub struct Store {
    lock: PathBuf,
    commits: PathBuf,
    blobs: PathBuf,
}

impl Store {
    pub fn new(path: &Path) -> Self {
        Self {
            lock: path.join("lock"),
            commits: path.join("commits"),
            blobs: path.join("blobs"),
        }
    }

    pub fn layout(
        &self,
        revision: &Revision,
    ) -> Option<Layout> {
        Layout::in_store(&self.commits, &self.blobs, revision)
    }

    /// Notes that the checkout at `layout`, if there is one, was used just now.
    pub async fn mark_used(
        &self,
        layout: &Layout,
    ) {
        match fs::touch(&layout.record).await {
            Err(error) if error.kind() != io::ErrorKind::NotFound => {
                tracing::warn!(%error, path = %layout.record.display(), "unable to note that a checkout was used");
            },
            _ => {},
        }
    }

    /// The checkout of `commit` of the repository that goes by `name` on disk.
    pub fn layout_named(
        &self,
        name: &str,
        commit: &str,
    ) -> Layout {
        Layout::of_commit(&self.commits.join(name), commit, &self.blobs)
    }

    /// Keeps the store from being pruned for as long as the returned lock is alive.
    pub async fn enter(&self) -> io::Result<FileLock> {
        FileLock::acquire(&self.lock, FileLockMode::Shared).await
    }

    /// [`enter`](Self::enter) that gives up instead of waiting for the store to be pruned.
    pub async fn try_enter(&self) -> io::Result<Option<FileLock>> {
        FileLock::try_acquire_with(&self.lock, FileLockMode::Shared).await
    }

    /// Removes what nothing accounts for: commits without a record, and content that no commit
    /// has a file for. Given the records of the commits its caller has a use for, it also
    /// removes every other commit that has not been used for [`RETENTION`].
    ///
    /// A commit that is in use stays. When anything else is going on in the store this does
    /// nothing; there is always a later occasion.
    pub async fn prune(
        &self,
        wanted: Option<&HashSet<PathBuf>>,
    ) -> io::Result<()> {
        let Some(_alone) = FileLock::try_acquire_with(&self.lock, FileLockMode::Exclusive).await? else {
            return Ok(());
        };
        let mut referenced = HashSet::new();
        for repository in entries(&self.commits).await? {
            let commits = entries(&repository).await?.iter().filter_map(|path| stem(path)).collect::<BTreeSet<_>>();
            for commit in commits {
                let layout = Layout::of_commit(&repository, &commit, &self.blobs);
                let record = Record::read(&layout).await;
                let kept = record.is_some()
                    && match wanted {
                        Some(wanted) => wanted.contains(&layout.record) || !is_unused(&layout).await,
                        None => true,
                    };
                if (kept || !remove_commit(&repository, &commit, &layout).await?)
                    && let Some(record) = record
                {
                    referenced.extend(record.manifest.files.into_iter().map(|file| file.hash.hex().to_string()));
                }
            }
            if entries(&repository).await?.is_empty() {
                remove(&repository).await?;
            }
        }
        for path in entries(&self.blobs).await? {
            let is_claim = path.extension().is_some_and(|extension| extension == CLAIM_EXTENSION);
            if is_claim || !stem(&path).is_some_and(|hash| referenced.contains(&hash)) {
                remove(&path).await?;
            }
        }
        Ok(())
    }
}

/// Whether the checkout has gone unused for as long as one is kept.
async fn is_unused(layout: &Layout) -> bool {
    let used = fs::file_modified(&layout.record).await.ok();
    used.and_then(|used| SystemTime::now().duration_since(used).ok()).is_some_and(|unused| unused >= RETENTION)
}

/// Removes everything a repository's directory holds for a commit, unless the commit is in use.
/// The caller holds the store's lock exclusively, so nobody is on their way to the commit's lock.
async fn remove_commit(
    repository: &Path,
    commit: &str,
    layout: &Layout,
) -> io::Result<bool> {
    let Some(lock) = FileLock::try_acquire_with(&layout.lock, FileLockMode::Exclusive).await? else {
        return Ok(false);
    };
    // The record goes first, for good: without it the rest is debris, however far the removal gets.
    if_present(fs::remove_file(&layout.record).await)?;
    layout.sync().await?;
    drop(lock);
    for path in entries(repository).await? {
        if stem(&path).as_deref() == Some(commit) {
            remove(&path).await?;
        }
    }
    Ok(true)
}

/// What a name in the store is about: a commit or a hash, which everything kept for it starts with.
fn stem(path: &Path) -> Option<String> {
    Some(path.file_name()?.to_str()?.split('.').next()?.to_string())
}

async fn entries(directory: &Path) -> io::Result<Vec<PathBuf>> {
    Ok(if_present(fs::read_dir(directory).await)?.unwrap_or_default())
}

async fn remove(path: &Path) -> io::Result<()> {
    let removed = if fs::is_dir_no_follow(path).await {
        fs::remove_dir_all(path).await
    } else {
        fs::remove_file(path).await
    };
    if_present(removed).map(drop)
}
