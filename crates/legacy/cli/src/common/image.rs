use std::time::Duration;

use base64::{Engine, engine::general_purpose::STANDARD as BASE64_STANDARD};
use futures_util::StreamExt;

const URL_SCHEMES: [&str; 3] = ["http://", "https://", "data:"];
const DOWNLOAD_TIMEOUT: Duration = Duration::from_secs(30);
const MAX_DOWNLOAD_BYTES: usize = 64 * 1024 * 1024;
const USER_AGENT: &str = concat!(env!("CARGO_PKG_NAME"), "/", env!("CARGO_PKG_VERSION"));

pub fn is_url(source: &str) -> bool {
    URL_SCHEMES.iter().any(|scheme| source.starts_with(scheme))
}

/// Downloads an http(s) image or decodes a base64 data URL image.
pub async fn load_url(url: &str) -> Result<Vec<u8>, String> {
    if url.starts_with("data:") {
        decode_data_url(url)
    } else if is_url(url) {
        download(url, MAX_DOWNLOAD_BYTES, DOWNLOAD_TIMEOUT).await
    } else {
        Err(format!("{url:?} is not an http(s) or data URL"))
    }
}

/// Decodes a base64 data URL image.
pub fn decode_data_url(url: &str) -> Result<Vec<u8>, String> {
    let (header, payload) = url.split_once(',').ok_or("Image data URL has no payload")?;
    if !header.starts_with("data:") {
        return Err("Image must be a data URL".to_string());
    }
    if !header.ends_with(";base64") {
        return Err("Image data URL must be base64 encoded".to_string());
    }
    BASE64_STANDARD.decode(payload).map_err(|error| format!("Invalid image data URL: {error}"))
}

async fn download(
    url: &str,
    max_bytes: usize,
    timeout: Duration,
) -> Result<Vec<u8>, String> {
    let client = reqwest::Client::builder().user_agent(USER_AGENT).build().map_err(|error| error.to_string())?;
    let response = client
        .get(url)
        .timeout(timeout)
        .send()
        .await
        .and_then(reqwest::Response::error_for_status)
        .map_err(|error| error.to_string())?;
    read_response(response, max_bytes).await
}

async fn read_response(
    response: reqwest::Response,
    max_bytes: usize,
) -> Result<Vec<u8>, String> {
    let over_max_download_size = format!("File size exceeds the {max_bytes} bytes");

    if response.content_length().is_some_and(|length| length > max_bytes as u64) {
        return Err(over_max_download_size);
    }

    let mut bytes = Vec::new();
    let mut body = response.bytes_stream();
    while let Some(chunk) = body.next().await {
        let chunk = chunk.map_err(|error| error.to_string())?;
        if chunk.len() > max_bytes - bytes.len() {
            return Err(over_max_download_size);
        }
        bytes.extend_from_slice(&chunk);
    }

    Ok(bytes)
}

#[cfg(test)]
#[path = "../../unit/common/image_test.rs"]
mod tests;
