use base64::{Engine, engine::general_purpose::STANDARD as BASE64_STANDARD};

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

#[cfg(test)]
#[path = "../../unit/common/image_test.rs"]
mod tests;
