//! Managed model checkouts.
//!
//! A checkout is a directory with the files of one commit of a repository, laid out as in the
//! repository. Three things belong to it:
//!
//! - its [`Record`](record::Record) of which commit that is and which of its files have
//!   arrived. The checkout is usable exactly when the record says it is complete.
//! - its lock, held shared by whoever reads the checkout and exclusive by whoever changes it.
//!   Engines in different processes take turns through it.
//! - a place where the content of its files is fetched to, named by hash, before it enters the
//!   checkout.
//!
//! Where checkouts are and how many a repository has is the [`StorageMode`]:
//!
//! - [`InPlace`](StorageMode::InPlace): `models/org--name/` is the repository's one checkout,
//!   with `org--name.json`, `org--name.lock` and, while it is incomplete, `org--name.partial/`
//!   next to it. Fetching another commit turns the checkout into that commit.
//! - [`ContentAddressed`](StorageMode::ContentAddressed): every commit has a checkout in
//!   `store/`, and the checkouts share the content of their files. See [`Store`](store::Store).
//!
//! The base directory names the format of all this in its `version` file, and an engine only
//! uses a directory whose format it knows. See [`FORMAT_VERSION`].
//! Engines from before there were formats keep their models in place. The first engine to keep
//! its own in a store finds those models there as well, see [`in_place`], and the engines that
//! downloaded them go on finding them where they were: a store never removes anything there.
//!
//! The hub is trusted to serve the content it lists; nothing here reads a file back to check
//! it unless [asked to](Storage::verify). What is not trusted is that a write has reached the disk. A file enters a checkout, and
//! then the record, only after it was flushed, and an interrupted transfer continues from the
//! last point it flushed. A power loss can therefore cost progress and nothing else.

mod config;
mod directory;
mod download;
mod entry;
mod error;
mod hash;
mod hub;
mod in_place;
mod layout;
mod manifest;
mod mode;
mod path;
mod record;
mod state;
mod storage;
mod store;
mod verify;

pub use config::Config;
pub use directory::FORMAT_VERSION;
pub use download_manager::{BearerToken, DownloadManagerType};
pub use error::StorageError;
pub use hash::is_commit_hash;
pub use hub::{HUGGING_FACE_URL, MODELSCOPE_URL};
pub use mode::StorageMode;
pub use path::default_base_path;
pub use state::{DownloadPhase, DownloadState};
pub use storage::Storage;
pub use store::RETENTION;

fn if_present<T>(result: std::io::Result<T>) -> std::io::Result<Option<T>> {
    match result {
        Ok(value) => Ok(Some(value)),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(error),
    }
}
