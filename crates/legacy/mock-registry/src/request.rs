use http::{
    Method,
    header::{AUTHORIZATION, CONTENT_LENGTH, RANGE},
};
use tokio::{io::AsyncReadExt, net::TcpStream};

use crate::{Error, Result};

const REQUEST_HEADER_LIMIT: usize = 16 * 1024;
const HEADERS_END: &[u8] = b"\r\n\r\n";

/// A request the server received, as tests inspect it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Request {
    pub method: Method,
    /// The request path without its query string.
    pub path: String,
    pub query: Option<String>,
    pub range: Option<String>,
    pub authorization: Option<String>,
}

pub(crate) async fn read_request(stream: &mut TcpStream) -> Result<Request> {
    let mut received = Vec::new();
    let mut buffer = [0_u8; 1024];
    let headers_length = loop {
        if let Some(position) = received.windows(HEADERS_END.len()).position(|window| window == HEADERS_END) {
            break position + HEADERS_END.len();
        }
        let read = stream.read(&mut buffer).await?;
        if read == 0 {
            return Err(Error::RequestEndedEarly);
        }
        received.extend_from_slice(&buffer[..read]);
        if received.len() > REQUEST_HEADER_LIMIT {
            return Err(Error::RequestHeadersTooLarge {
                limit: REQUEST_HEADER_LIMIT,
            });
        }
    };

    let mut headers = [httparse::EMPTY_HEADER; 32];
    let mut parsed = httparse::Request::new(&mut headers);
    parsed.parse(&received)?;
    let method =
        Method::from_bytes(parsed.method.ok_or(Error::MissingRequestMethod)?.as_bytes()).map_err(http::Error::from)?;
    let target = parsed.path.ok_or(Error::MissingRequestPath)?;
    let (path, query) = match target.split_once('?') {
        Some((path, query)) => (path.to_string(), Some(query.to_string())),
        None => (target.to_string(), None),
    };
    let header = |name: http::HeaderName| {
        parsed
            .headers
            .iter()
            .find(|header| header.name.eq_ignore_ascii_case(name.as_str()))
            .and_then(|header| std::str::from_utf8(header.value).ok())
            .map(str::to_string)
    };
    let range = header(RANGE);
    let authorization = header(AUTHORIZATION);
    let body_length = header(CONTENT_LENGTH).and_then(|length| length.parse::<usize>().ok()).unwrap_or(0);

    // Closing a socket with unread data resets the connection before the client reads the response.
    let mut body_remaining = body_length.saturating_sub(received.len() - headers_length);
    while body_remaining > 0 {
        let read = stream.read(&mut buffer).await?;
        if read == 0 {
            return Err(Error::RequestEndedEarly);
        }
        body_remaining = body_remaining.saturating_sub(read);
    }

    Ok(Request {
        method,
        path,
        query,
        range,
        authorization,
    })
}
