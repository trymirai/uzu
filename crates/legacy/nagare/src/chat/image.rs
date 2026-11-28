use std::{io, time::Duration};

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
    let image_urls = messages.iter().flat_map(|message| &message.content).filter_map(|block| match block {
        ChatContentBlock::Image {
            url,
        } => Some(url.as_str()),
        _ => None,
    });

    let hashes = image_urls.map(get_image_hash).collect::<Result<Vec<_>, _>>().map_err(ChatSessionError::backend)?;
    Ok(hashes)
}

pub(crate) fn get_msg_image_urls(message: &ChatMessage) -> impl Iterator<Item = &str> {
    message.content.iter().filter_map(|block| match block {
        ChatContentBlock::Image {
            url,
        } => Some(url.as_str()),
        _ => None,
    })
}

fn get_image_hash(url: &str) -> Result<ImageHash, io::Error> {
    if is_remote(url) {
        Ok(*blake3::hash(url.as_bytes()).as_bytes())
    } else {
        let bytes = std::fs::read(url)?;
        Ok(*blake3::hash(&bytes).as_bytes())
    }
}

pub(crate) async fn load_images(images: &mut [StreamImage]) -> Result<(), ChatSessionError> {
    for image in images {
        image.rgb_bytes = if is_remote(&image.url) {
            download_file(&image.url, MAX_IMAGE_DOWNLOAD_BYTES, IMAGE_DOWNLOAD_TIMEOUT).await?
        } else {
            std::fs::read(&image.url).map_err(|error| ChatSessionError::backend(format!("{}: {error}", image.url)))?
        };
    }
    Ok(())
}

async fn download_file(
    url: &str,
    max_bytes: usize,
    timeout: Duration,
) -> Result<Vec<u8>, ChatSessionError> {
    let over_max_download_size = || ChatSessionError::backend(format!("File size exceed the {max_bytes} bytes"));

    let client = reqwest::Client::builder().user_agent(USER_AGENT).build().map_err(ChatSessionError::backend)?;
    let response = client
        .get(url)
        .timeout(timeout)
        .send()
        .await
        .and_then(reqwest::Response::error_for_status)
        .map_err(ChatSessionError::backend)?;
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

fn is_remote(url: &str) -> bool {
    url.starts_with("http://") || url.starts_with("https://")
}
