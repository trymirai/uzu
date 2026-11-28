use super::{ChatContentBlock, parse_user_message};

#[test]
fn leading_images_precede_the_caption_in_input_order() {
    let message =
        parse_user_message("@image local photo.png\r\n@image https://example.com/photo.jpg\nCompare them").unwrap();
    assert_eq!(
        message.content,
        [
            ChatContentBlock::Image {
                url: "local photo.png".into(),
            },
            ChatContentBlock::Image {
                url: "https://example.com/photo.jpg".into(),
            },
            ChatContentBlock::Text {
                value: "Compare them".into(),
            },
        ]
    );
}

#[test]
fn image_only_prompt_contains_one_block() {
    let message = parse_user_message("@image photo.png").unwrap();
    assert_eq!(
        message.content,
        [ChatContentBlock::Image {
            url: "photo.png".into()
        }]
    );
}

#[test]
fn non_directive_text_is_preserved_verbatim() {
    for prompt in ["", "@imagery", "Caption\n@image photo.png"] {
        let message = parse_user_message(prompt).unwrap();
        assert_eq!(
            message.content,
            [ChatContentBlock::Text {
                value: prompt.into()
            }]
        );
    }
}

#[test]
fn image_directive_requires_a_source_on_the_same_line() {
    for prompt in ["@image", "@image   \nCaption"] {
        assert_eq!(parse_user_message(prompt).unwrap_err(), "Expected a path or URL after @image");
    }
}
