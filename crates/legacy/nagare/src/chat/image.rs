use shoji::types::session::chat::{ChatContentBlock, ChatMessage};

pub(crate) type ImageHash = [u8; 32];

pub(crate) fn get_image_hashes(messages: &[&ChatMessage]) -> Vec<ImageHash> {
    messages.iter().flat_map(|message| get_msg_images(message)).map(|bytes| *blake3::hash(bytes).as_bytes()).collect()
}

pub(crate) fn get_msg_images(message: &ChatMessage) -> impl Iterator<Item = &[u8]> {
    message.content.iter().filter_map(|block| match block {
        ChatContentBlock::Image {
            bytes,
        } => Some(bytes.as_slice()),
        _ => None,
    })
}
