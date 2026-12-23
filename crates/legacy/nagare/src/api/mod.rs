mod client;
mod endpoint;
mod error;
mod is_transient;
mod retry_config;
#[cfg(target_os = "watchos")]
mod url_session;

pub use client::Client;
pub use endpoint::Endpoint;
pub use error::Error;
pub use is_transient::IsTransient;
pub use retry_config::RetryConfig;
#[cfg(target_os = "watchos")]
pub use url_session::execute as url_session_execute;
