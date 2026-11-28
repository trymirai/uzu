use std::time::Duration;

use base64::{Engine, engine::general_purpose::STANDARD as BASE64_STANDARD};
use futures::StreamExt;
use shoji::{
    traits::backend::chat_token::StreamImage,
    types::session::chat::{ChatContentBlock, ChatMessage},
};

use crate::chat::ChatSessionError;

const IMAGE_DOWNLOAD_TIMEOUT: Duration = Duration::from_secs(30);
const MAX_IMAGE_DOWNLOAD_BYTES: usize = 64 * 1024 * 1024;
const USER_AGENT: &str = concat!(env!("CARGO_PKG_NAME"), "/", env!("CARGO_PKG_VERSION"));

pub(crate) type ImageHash = [u8; 32];

pub(crate) fn get_image_hashes(messages: &[ChatMessage]) -> Result<Vec<ImageHash>, ChatSessionError> {
    let image_urls = messages.iter().flat_map(get_msg_image_urls);
    image_urls.map(get_image_hash).collect()
}

pub(crate) fn get_msg_image_urls(message: &ChatMessage) -> impl Iterator<Item = &str> {
    message.content.iter().filter_map(|block| match block {
        ChatContentBlock::Image {
            url,
        } => Some(url.as_str()),
        _ => None,
    })
}

fn get_image_hash(url: &str) -> Result<ImageHash, ChatSessionError> {
    if is_remote(url) || is_data(url) {
        Ok(*blake3::hash(url.as_bytes()).as_bytes())
    } else {
        let bytes = std::fs::read(url)
            .map_err(|error| ChatSessionError::backend(format!("Reading image {url:?}: {error}")))?;
        Ok(*blake3::hash(&bytes).as_bytes())
    }
}

pub(crate) async fn load_images(images: &mut [StreamImage]) -> Result<(), ChatSessionError> {
    for image in images {
        image.rgb_bytes = if is_remote(&image.url) {
            download_file(&image.url, MAX_IMAGE_DOWNLOAD_BYTES, IMAGE_DOWNLOAD_TIMEOUT).await?
        } else if is_data(&image.url) {
            let (bytes, header_length) = decode_data_url(&image.url).map_err(ChatSessionError::backend)?;
            image.url.truncate(header_length);
            bytes
        } else {
            std::fs::read(&image.url).map_err(|error| ChatSessionError::backend(format!("{}: {error}", image.url)))?
        };
    }
    Ok(())
}

fn decode_data_url(url: &str) -> Result<(Vec<u8>, usize), String> {
    let (header, payload) = url.split_once(',').ok_or("Image data URL has no payload")?;
    if !header.ends_with(";base64") {
        return Err("Image data URL must be base64 encoded".to_string());
    }

    let bytes = BASE64_STANDARD.decode(payload).map_err(|error| format!("Invalid image data URL: {error}"))?;
    Ok((bytes, header.len()))
}

async fn download_file(
    url: &str,
    max_bytes: usize,
    timeout: Duration,
) -> Result<Vec<u8>, ChatSessionError> {
    let client = reqwest::Client::builder().user_agent(USER_AGENT).build().map_err(ChatSessionError::backend)?;
    let response = client
        .get(url)
        .timeout(timeout)
        .send()
        .await
        .and_then(reqwest::Response::error_for_status)
        .map_err(ChatSessionError::backend)?;
    read_response(response, max_bytes).await
}

async fn read_response(
    response: reqwest::Response,
    max_bytes: usize,
) -> Result<Vec<u8>, ChatSessionError> {
    let over_max_download_size = || ChatSessionError::backend(format!("File size exceed the {max_bytes} bytes"));

    if response.content_length().is_some_and(|length| length > max_bytes as u64) {
        return Err(over_max_download_size());
    }

    let mut bytes = Vec::new();
    let mut body = response.bytes_stream();
    while let Some(chunk) = body.next().await {
        let chunk = chunk.map_err(ChatSessionError::backend)?;
        if chunk.len() > max_bytes - bytes.len() {
            return Err(over_max_download_size());
        }
        bytes.extend_from_slice(&chunk);
    }

    Ok(bytes)
}

fn is_data(url: &str) -> bool {
    url.starts_with("data:")
}

fn is_remote(url: &str) -> bool {
    url.starts_with("http://") || url.starts_with("https://")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(not(target_family = "wasm"))]
    #[tokio::test]
    async fn file_stream_enforces_limit_without_content_length() {
        for (limit, accepted) in [(4, true), (3, false)] {
            let chunks = futures::stream::iter([Ok::<_, std::io::Error>(b"ab".to_vec()), Ok(b"cd".to_vec())]);
            let response = reqwest::Response::from(http::Response::new(reqwest::Body::wrap_stream(chunks)));
            assert_eq!(response.content_length(), None);
            let result = read_response(response, limit).await;
            if accepted {
                assert_eq!(result.unwrap(), b"abcd");
            } else {
                assert!(result.unwrap_err().to_string().contains("exceed the 3 bytes"));
            }
        }
    }

    #[tokio::test]
    async fn data_url_image_loads_without_a_file() {
        let url = "data:image/png;base64,aGVsbG8=";
        assert_eq!(get_image_hash(url).unwrap(), *blake3::hash(url.as_bytes()).as_bytes());

        let mut images = [StreamImage {
            url: url.to_owned(),
            rgb_bytes: Vec::new(),
        }];
        load_images(&mut images).await.unwrap();
        assert_eq!(images[0].rgb_bytes, b"hello");
        assert_eq!(images[0].url, "data:image/png;base64");

        for url in ["data:image/png;base64", "data:image/png,hello", "data:image/png;base64,***"] {
            let mut images = [StreamImage {
                url: url.to_owned(),
                rgb_bytes: Vec::new(),
            }];
            assert!(load_images(&mut images).await.is_err(), "url: {url}");
        }
    }
}
