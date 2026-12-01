use super::{UserPrompt, parse_user_prompt};

#[test]
fn leading_images_precede_the_caption_in_input_order() {
    let prompt =
        parse_user_prompt("@image local photo.png\r\n@image https://example.com/photo.jpg\nCompare them", true)
            .unwrap();
    assert_eq!(
        prompt,
        UserPrompt {
            image_sources: vec!["local photo.png".into(), "https://example.com/photo.jpg".into()],
            text: "Compare them".into(),
        }
    );
}

#[test]
fn image_only_prompt_has_no_text() {
    let prompt = parse_user_prompt("@image photo.png", true).unwrap();
    assert_eq!(
        prompt,
        UserPrompt {
            image_sources: vec!["photo.png".into()],
            text: String::new(),
        }
    );
}

#[test]
fn non_directive_text_is_preserved_verbatim() {
    for text in ["", "@imagery", "Caption\n@image photo.png"] {
        let prompt = parse_user_prompt(text, true).unwrap();
        assert_eq!(
            prompt,
            UserPrompt {
                image_sources: Vec::new(),
                text: text.into(),
            }
        );
    }
}

#[test]
fn image_directive_requires_a_source_on_the_same_line() {
    for prompt in ["@image", "@image   \nCaption"] {
        assert_eq!(parse_user_prompt(prompt, true).unwrap_err(), "Expected a path or URL after @image");
    }
}

#[test]
fn image_directive_requires_a_vision_model() {
    for prompt in ["@image photo.png", "@image https://example.com/photo.jpg\nDescribe it"] {
        assert_eq!(
            parse_user_prompt(prompt, false).unwrap_err(),
            "This model does not accept images; @image needs a vision model"
        );
    }
    for text in ["Describe it", "@imagery", "Caption\n@image photo.png"] {
        assert_eq!(parse_user_prompt(text, false).unwrap().text, text);
    }
}
