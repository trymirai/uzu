use std::{io, path::Path};

use kiban::fs::asyn as fs;
use serde::{Deserialize, Serialize};
use sha1::{
    Sha1,
    digest::{Digest, DynDigest},
};
use sha2::Sha256;

/// How much of a file is read and hashed at a time.
const CHUNK_BYTES: u64 = 8 * 1024 * 1024;

/// How the hub identifies the content of a file. Two files are the same exactly when their
/// hashes are; that is all the hashes are used for, unless a checkout is asked to be verified.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ContentHash {
    /// The git blob id, for files stored in git itself.
    GitBlobSha1(String),
    /// The SHA-256 of the content, for files stored as large files.
    Sha256(String),
}

impl ContentHash {
    pub fn hex(&self) -> &str {
        match self {
            Self::GitBlobSha1(hex) | Self::Sha256(hex) => hex,
        }
    }

    /// Whether the file at `path` has the content this is the hash of. Reads all of the file.
    pub async fn matches(
        &self,
        path: &Path,
    ) -> io::Result<bool> {
        let size = fs::file_length(path).await?;
        let mut hasher: Box<dyn DynDigest + Send> = match self {
            // Git hashes a file together with a header that says how long it is.
            Self::GitBlobSha1(_) => Box::new(Sha1::new_with_prefix(format!("blob {size}\0"))),
            Self::Sha256(_) => Box::new(Sha256::new()),
        };
        let mut hashed = 0;
        while hashed < size {
            let chunk = hashed..(hashed + CHUNK_BYTES).min(size);
            hashed = chunk.end;
            let bytes = fs::read_range(path, chunk).await?;
            hasher = kiban::rt::run_blocking(move || {
                hasher.update(&bytes);
                hasher
            })
            .await;
        }
        let hex = hasher.finalize().iter().map(|byte| format!("{byte:02x}")).collect::<String>();
        Ok(hex == self.hex())
    }
}

/// Whether `value` is a full git commit hash, as opposed to a branch, a tag or an abbreviation.
pub fn is_commit_hash(value: &str) -> bool {
    is_lower_hex(value, 40)
}

pub(super) fn is_lower_hex(
    value: &str,
    length: usize,
) -> bool {
    value.len() == length && value.bytes().all(|byte| byte.is_ascii_digit() || matches!(byte, b'a'..=b'f'))
}
