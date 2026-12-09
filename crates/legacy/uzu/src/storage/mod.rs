//! Managed model checkouts.
//!
//! Every repository owns four siblings in the models directory, named after the repository with
//! `/` written as `--`:
//!
//! - `org--name/` is the checkout: the files of one commit, laid out as in the repository.
//! - `org--name.json` is the [`Record`](record::Record) of which commit that is and which of its
//!   files have arrived. The checkout is usable exactly when the record says it is complete.
//! - `org--name.partial/` holds downloads in flight, named by content hash. It exists only
//!   while the checkout is incomplete.
//! - `org--name.lock` is locked shared by whoever reads the checkout and exclusive by whoever
//!   changes it. Engines in different processes, which may want different commits of the same
//!   repository, take turns through it.
//!
//! The hub is trusted to serve the content it lists; nothing here reads a file back to check it.
//! What is not trusted is that a write has reached the disk. A file enters the checkout, and
//! then the record, only after it was flushed, and an interrupted transfer continues from the
//! last point it flushed. A power loss can therefore cost progress and nothing else.

mod config;
mod download;
mod entry;
mod error;
mod hash;
mod hub;
mod layout;
mod manifest;
mod path;
mod record;
mod state;
mod storage;

pub use config::Config;
pub use download_manager::{BearerToken, DownloadManagerType};
pub use error::StorageError;
pub use hash::is_commit_hash;
pub use hub::HUGGING_FACE_URL;
pub use path::default_base_path;
pub use state::{DownloadPhase, DownloadState};
pub use storage::Storage;
