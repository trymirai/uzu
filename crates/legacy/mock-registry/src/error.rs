#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("mock server IO error: {0}")]
    Io(#[from] std::io::Error),

    #[error("mock server HTTP build error: {0}")]
    Http(#[from] http::Error),

    #[error("mock server HTTP parse error: {0}")]
    HttpParse(#[from] httparse::Error),

    #[error("mock server invalid header value: {0}")]
    InvalidHeaderValue(#[from] http::header::ToStrError),

    #[error("mock server request is missing method")]
    MissingRequestMethod,

    #[error("mock server request is missing path")]
    MissingRequestPath,

    #[error("mock server request ended before it was complete")]
    RequestEndedEarly,

    #[error("mock server request headers exceed {limit} bytes")]
    RequestHeadersTooLarge {
        limit: usize,
    },

    #[error("mock server file not found: {name}")]
    FileNotFound {
        name: String,
    },
}

pub type Result<T> = std::result::Result<T, Error>;
