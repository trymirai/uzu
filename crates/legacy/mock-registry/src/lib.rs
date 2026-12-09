//! Local HTTP stand-ins for the services model downloads talk to.
//!
//! [`MockFiles`] serves a fixed set of files. [`MockRegistry`] is the Mirai catalog together with
//! the Hugging Face hub it points at. Both serve byte ranges and can inject transfer faults.

mod artifact_path;
mod behavior;
mod bytes;
mod error;
mod mock_files;
mod mock_registry;
mod request;
mod response;
mod server;

pub use artifact_path::artifact_path;
pub use behavior::Behavior;
pub use error::{Error, Result};
pub use http::StatusCode;
pub use mock_files::{MockFiles, ServedFile};
pub use mock_registry::{CatalogEntry, MockRegistry};
pub use request::Request;
