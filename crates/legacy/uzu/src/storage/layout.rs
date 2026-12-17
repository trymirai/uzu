use std::{
    io,
    path::{Path, PathBuf},
};

use kiban::fs::asyn as fs;

use super::{entry::Revision, hash::ContentHash, if_present, manifest::ManifestFile};

const RESERVED_SUFFIXES: [&str; 3] = [".json", ".lock", ".partial"];

/// Where one checkout and what belongs to it live.
#[derive(Debug, Clone)]
pub struct Layout {
    pub checkout: PathBuf,
    pub record: PathBuf,
    pub lock: PathBuf,
    pub content: Content,
}

/// Where the files of a checkout are fetched to, each named by the hash of its content.
#[derive(Debug, Clone)]
pub enum Content {
    /// A directory of the checkout's own. A fetched file moves from it into the checkout.
    Partial(PathBuf),
    /// The blobs of the store the checkout is in. A fetched file stays there, for every
    /// checkout that has a file with this content to link to.
    Blobs(PathBuf),
}

impl Layout {
    /// The one checkout a repository has in a models directory, whichever commit it is at.
    /// `None` when the repository identifier cannot be turned into a directory name.
    pub fn in_place(
        models_path: &Path,
        repository: &str,
    ) -> Option<Self> {
        Some(Self::in_place_named(models_path, &directory_name(repository)?))
    }

    /// The checkout that goes by `name` in a models directory.
    pub fn in_place_named(
        models_path: &Path,
        name: &str,
    ) -> Self {
        Self {
            checkout: models_path.join(name),
            record: models_path.join(format!("{name}.json")),
            lock: models_path.join(format!("{name}.lock")),
            content: Content::Partial(models_path.join(format!("{name}.partial"))),
        }
    }

    /// The checkout of one commit in a store, next to those of the repository's other commits.
    /// `None` when the repository identifier cannot be turned into a directory name.
    pub fn in_store(
        commits_path: &Path,
        blobs_path: &Path,
        revision: &Revision,
    ) -> Option<Self> {
        let repository = commits_path.join(directory_name(&revision.repository)?);
        Some(Self::of_commit(&repository, &revision.commit, blobs_path))
    }

    /// The checkout of `commit` in the directory a store keeps for one repository.
    pub fn of_commit(
        repository: &Path,
        commit: &str,
        blobs_path: &Path,
    ) -> Self {
        Self {
            checkout: repository.join(commit),
            record: repository.join(format!("{commit}.json")),
            lock: repository.join(format!("{commit}.lock")),
            content: Content::Blobs(blobs_path.to_path_buf()),
        }
    }

    /// Returns once changes to which of the checkout's entries exist would survive a power loss.
    pub async fn sync(&self) -> io::Result<()> {
        match self.record.parent() {
            Some(directory) => fs::sync_dir(directory).await,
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

    /// Where a file with this content is fetched to. Under this very name it is whole; while it
    /// is on its way, what there is of it is under names that start with this one and a `.`.
    pub fn content_file(
        &self,
        hash: &ContentHash,
    ) -> PathBuf {
        let (Content::Partial(directory) | Content::Blobs(directory)) = &self.content;
        directory.join(hash.hex())
    }

    /// The lock to hold while fetching content that other checkouts can fetch as well.
    pub fn content_claim(
        &self,
        hash: &ContentHash,
    ) -> Option<PathBuf> {
        match &self.content {
            Content::Partial(_) => None,
            Content::Blobs(directory) => Some(directory.join(format!("{}.{CLAIM_EXTENSION}", hash.hex()))),
        }
    }

    /// Gives fetched content its place in the checkout.
    pub async fn place(
        &self,
        file: &ManifestFile,
    ) -> io::Result<()> {
        let fetched = self.content_file(&file.hash);
        let destination = self.file(&file.path);
        if let Some(directory) = destination.parent() {
            fs::create_dir_all(directory).await?;
        }
        match &self.content {
            Content::Partial(_) => fs::rename(&fetched, &destination).await,
            Content::Blobs(_) => {
                // The file in the checkout is the blob under another name: writing to either
                // would change the file in every checkout that has it. Set on every link, so
                // that a blob whose permissions did not reach the disk is protected by the next.
                fs::set_read_only(&fetched).await?;
                fs::hard_link(&fetched, &destination).await.map_err(|error| {
                    io::Error::new(error.kind(), format!("unable to link {} to its content: {error}", file.path))
                })
            },
        }
    }
}

impl Layout {
    /// Takes a file out of the checkout, and its content out of where it was fetched to, so
    /// that a download fetches it anew. The caller holds the checkout's lock exclusively, and
    /// the [claim](Self::content_claim) to the content where there is one.
    pub async fn discard(
        &self,
        file: &ManifestFile,
    ) -> io::Result<()> {
        if_present(fs::remove_file(self.content_file(&file.hash)).await)?;
        if_present(fs::remove_file(self.file(&file.path)).await)?;
        Ok(())
    }
}

/// The extension of the locks that [`Layout::content_claim`] names.
pub const CLAIM_EXTENSION: &str = "claim";

/// The name a repository goes by on disk: its identifier with `/` written as `--`.
fn directory_name(repository: &str) -> Option<String> {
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
    valid.then(|| segments.join("--"))
}

/// Whether a path listed by the hub stays inside the checkout on every platform.
pub fn is_checkout_path(path: &str) -> bool {
    !path.contains(['\\', ':', '\0']) && path.split('/').all(|segment| !matches!(segment, "" | "." | ".."))
}
