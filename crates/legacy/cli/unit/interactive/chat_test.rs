use super::{ChatContentBlock, user_message};

#[test]
fn old_image_directive_is_literal_text() {
    let prompt = "@image ~/Pictures/example.png\nDescribe this";
    let message = user_message(prompt.into(), Vec::new());
    assert!(matches!(&message.content[..], [ChatContentBlock::Text { value }] if value == prompt));
}

#[test]
fn inline_images_follow_cursor_edits_and_submission_order() {
    use crate::interactive::components::RenderedText;
    let mut draft = RenderedText::new();
    draft.insert_text("Hi!  why?");
    for _ in 0..5 {
        draft.move_position_left();
    }
    draft.insert_image(vec![1]);
    draft.move_position_left();
    draft.insert_image(vec![2]);
    draft.insert_image(vec![3]);
    draft.remove_character();
    assert_eq!(draft.original_text, "Hi! [Image #2][Image #1] why?");
    let message = user_message(draft.original_text, draft.images);
    assert!(matches!(&message.content[..],
        [ChatContentBlock::Text { value: intro }, ChatContentBlock::Image { bytes: second },
         ChatContentBlock::Image { bytes: first }, ChatContentBlock::Text { value: question }]
        if intro == "Hi! " && first == &[1] && second == &[2] && question == " why?"
    ));
}

#[test]
fn pasted_images_reuse_deleted_numbers() {
    use crate::interactive::components::RenderedText;
    let mut draft = RenderedText::new();
    draft.insert_image(vec![1]);
    draft.remove_character();
    draft.insert_image(vec![2]);
    assert_eq!(draft.original_text, "[Image #1]");

    draft.insert_image(vec![3]);
    draft.move_position_to_start();
    draft.remove_next_character();
    draft.move_position_to_end();
    draft.insert_image(vec![4]);
    assert_eq!(draft.original_text, "[Image #2][Image #1]");
    let message = user_message(draft.original_text, draft.images);
    assert!(
        matches!(&message.content[..], [ChatContentBlock::Image { bytes: first }, ChatContentBlock::Image { bytes: second }] if first == &[3] && second == &[4])
    );
}
