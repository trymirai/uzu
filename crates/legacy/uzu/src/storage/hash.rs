use serde::{Deserialize, Serialize};

/// How the hub identifies the content of a file. Two files of a repository are the same exactly
/// when their hashes are; that is all the hashes are used for.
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
