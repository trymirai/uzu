use futures_util::{StreamExt, stream};

use super::*;

#[tokio::test]
async fn pasted_image_paths_attach_files_between_caption_fragments() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../docs/images/headers/cli.jpg");
    let events = [
        "Hi! ".to_string(),
        format!("'{}' '{}'", path.display(), path.with_file_name("uzu.jpg").display()),
        "what's on this image?".to_string(),
    ]
    .map(TerminalEvent::BracketedPaste);
    let frames = element! {
        TextInput(
            maximal_width: 80u16,
            focus: TextInputFocus::Full,
            accepts_images: true,
        )
    }
    .mock_terminal_render_loop(MockTerminalConfig::with_events(stream::iter(events)))
    .take(2)
    .collect::<Vec<_>>()
    .await;
    assert!(frames.last().unwrap().to_string().contains("Hi! [Image #1][Image #2]what's on this image?"));
}
