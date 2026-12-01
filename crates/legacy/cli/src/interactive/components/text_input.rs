use std::{
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
    time::Duration,
};

use iocraft::prelude::*;
use tokio::sync::watch;

use crate::interactive::{components::RenderedText, helpers::SYMBOL_LINE_CONTINUATION, util::types_text};

const ENTER_SUBMIT_DELAY: Duration = Duration::from_millis(50);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum InputType {
    #[default]
    Text,
    Secret,
}

impl InputType {
    fn is_secret(&self) -> bool {
        *self == Self::Secret
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Default)]
pub enum TextInputFocus {
    #[default]
    Disabled,
    Minimal,
    Full,
}

impl TextInputFocus {
    pub fn is_disabled(&self) -> bool {
        *self == Self::Disabled
    }

    pub fn is_minimal(&self) -> bool {
        *self == Self::Minimal
    }
}

#[derive(Default, Props)]
pub struct TextInputProps {
    pub maximal_width: u16,
    pub focus: TextInputFocus,
    pub r#type: InputType,
    pub accepts_images: bool,
    pub on_paste_status: Handler<String>,
    pub on_change: HandlerMut<'static, String>,
    pub on_submit: HandlerMut<'static, (String, Vec<super::InlineImage>)>,
}

#[derive(Default)]
struct TextInputHandlers {
    on_change: HandlerMut<'static, String>,
    on_submit: HandlerMut<'static, (String, Vec<super::InlineImage>)>,
}

#[component]
pub fn TextInput(
    props: &mut TextInputProps,
    mut hooks: Hooks,
) -> impl Into<AnyElement<'static>> {
    let accepts_images = props.accepts_images;
    let on_paste_status = props.on_paste_status.clone();
    let maximal_width = props.maximal_width;
    let focus = props.focus;
    let r#type = props.r#type;
    let handlers = hooks.use_memo(|| Arc::new(Mutex::new(TextInputHandlers::default())), ());
    if let Ok(mut handlers) = handlers.lock() {
        handlers.on_change = props.on_change.take();
        handlers.on_submit = props.on_submit.take();
    }

    let mut state = hooks.use_state(RenderedText::new);
    let mut pending_enter_identifier = hooks.use_state(|| None::<u64>);
    let mut enter_identifier = hooks.use_state(|| 0u64);
    let (enter_timeout_sender, mut enter_timeout_receiver) = hooks.use_memo(|| watch::channel(None::<u64>), ());

    hooks.use_future({
        let handlers = handlers.clone();
        async move {
            while enter_timeout_receiver.changed().await.is_ok() {
                let Some(identifier) = *enter_timeout_receiver.borrow() else {
                    continue;
                };
                if pending_enter_identifier.try_get() != Some(Some(identifier)) {
                    continue;
                }
                pending_enter_identifier.set(None);

                let Some(mut state) = state.try_write() else {
                    continue;
                };
                // Most terminals send Shift+Enter as a plain Enter, so a typed Enter right after `\` starts a new line.
                // Pasted text never gets here: the next pasted key arrives before the delay ends.
                if state.previous_grapheme() == Some(SYMBOL_LINE_CONTINUATION) {
                    state.remove_character();
                    state.add_character('\n');
                    let text = state.original_text.clone();
                    drop(state);
                    if let Ok(mut handlers) = handlers.lock() {
                        (handlers.on_change)(text);
                    }
                    continue;
                }
                let text = std::mem::take(&mut state.original_text);
                let images = std::mem::take(&mut state.images);
                state.reset();
                drop(state);

                if let Ok(mut handlers) = handlers.lock() {
                    (handlers.on_change)(String::new());
                    (handlers.on_submit)((text, images));
                }
            }
        }
    });

    hooks.use_terminal_events(move |event| {
        if focus.is_disabled() {
            return;
        }
        let notify_change = {
            let handlers = handlers.clone();
            let state = state;
            move || {
                let Some(text) = state.try_read().map(|state| state.original_text.clone()) else {
                    return;
                };
                if let Ok(mut handlers) = handlers.lock() {
                    (handlers.on_change)(text);
                }
            }
        };

        let mut image_draft = state;
        let mut attach = |result: Result<Vec<Vec<u8>>, String>| match result {
            Ok(images) => {
                {
                    let mut draft = image_draft.write();
                    for bytes in images {
                        draft.insert_image(bytes);
                    }
                }
                on_paste_status(String::new());
                notify_change();
            },
            Err(error) => on_paste_status(error),
        };
        if let TerminalEvent::BracketedPaste(paste) = event {
            pending_enter_identifier.set(None);
            if accepts_images && let Some(paths) = pasted_image_paths(&paste) {
                attach(read_images(&paths).map_err(|error| error.to_string()));
            } else {
                state.write().insert_text(&paste.replace("\r\n", "\n").replace('\r', "\n"));
                notify_change();
            }
            return;
        }
        let TerminalEvent::Key(KeyEvent {
            code,
            kind,
            modifiers,
            ..
        }) = event
        else {
            return;
        };
        if kind == KeyEventKind::Release {
            return;
        }

        if pending_enter_identifier.try_get().flatten().is_some() {
            pending_enter_identifier.set(None);
            let Some(mut state) = state.try_write() else {
                return;
            };
            state.add_character('\n');
            drop(state);
            notify_change();
        }

        match code {
            KeyCode::Char('v')
                if accepts_images && modifiers == KeyModifiers::CONTROL && kind == KeyEventKind::Press =>
            {
                attach(clipboard_images().map_err(|error| format!("Could not paste an image: {error}")));
            },
            KeyCode::Char(character) if types_text(modifiers) => {
                state.write().add_character(character);
                notify_change();
            },
            KeyCode::Backspace => {
                state.write().remove_character();
                notify_change();
            },
            KeyCode::Delete => {
                state.write().remove_next_character();
                notify_change();
            },
            KeyCode::Esc if focus.is_minimal() => {
                state.write().reset();
                notify_change();
            },
            KeyCode::Left => state.write().move_position_left(),
            KeyCode::Right => state.write().move_position_right(),
            KeyCode::Up => {
                if focus.is_minimal() {
                    return;
                }
                state.write().move_position_up(maximal_width as usize);
            },
            KeyCode::Down => {
                if focus.is_minimal() {
                    return;
                }
                state.write().move_position_down(maximal_width as usize);
            },
            KeyCode::Home => {
                if focus.is_minimal() {
                    return;
                }
                state.write().move_position_to_start();
            },
            KeyCode::End => {
                if focus.is_minimal() {
                    return;
                }
                state.write().move_position_to_end();
            },
            KeyCode::Enter if modifiers.intersects(KeyModifiers::SHIFT) => {
                if focus.is_minimal() {
                    return;
                }
                state.write().add_character('\n');
                notify_change();
            },
            // Ctrl+J is a line feed, which every terminal sends as is.
            KeyCode::Char('j') if modifiers.contains(KeyModifiers::CONTROL) => {
                if focus.is_minimal() {
                    return;
                }
                state.write().add_character('\n');
                notify_change();
            },
            KeyCode::Enter => {
                if focus.is_minimal() {
                    return;
                }
                let indetifier = enter_identifier.get() + 1;
                enter_identifier.set(indetifier);
                pending_enter_identifier.set(Some(indetifier));

                let enter_timeout_sender = enter_timeout_sender.clone();
                tokio::spawn(async move {
                    tokio::time::sleep(ENTER_SUBMIT_DELAY).await;
                    let _ = enter_timeout_sender.send(Some(indetifier));
                });
            },
            _ => {},
        }
    });

    let segments = if r#type.is_secret() {
        let state = state.read();
        let hidden_text: String = state.original_text.chars().map(|_| '*').collect();
        let mut hidden = RenderedText::new();
        hidden.original_text = hidden_text;
        hidden.position = state.position;
        hidden.segments(maximal_width as usize)
    } else {
        state.read().segments(maximal_width as usize)
    };
    element! {
        View(width: maximal_width, height: segments.len().max(1) as u16, flex_direction: FlexDirection::Column) {
            #(segments.into_iter().map(|segment| element! {
                MixedText(contents: segment, wrap: TextWrap::NoWrap)
            }))
        }
    }
}

fn clipboard_images() -> anyhow::Result<Vec<Vec<u8>>> {
    use image::{ExtendedColorType, ImageEncoder, codecs::png::PngEncoder};
    let mut clipboard = arboard::Clipboard::new()?;
    if let Ok(paths) = clipboard.get().file_list()
        && !paths.is_empty()
        && paths.iter().all(|p| is_image_path(p))
    {
        return read_images(&paths);
    }
    let image = clipboard.get_image()?;
    let mut bytes = Vec::new();
    PngEncoder::new(&mut bytes).write_image(
        &image.bytes,
        image.width.try_into()?,
        image.height.try_into()?,
        ExtendedColorType::Rgba8,
    )?;
    Ok(vec![bytes])
}

fn read_images(paths: &[PathBuf]) -> anyhow::Result<Vec<Vec<u8>>> {
    use anyhow::Context;
    paths
        .iter()
        .map(|path| std::fs::read(path).with_context(|| format!("Could not attach {}", path.display())))
        .collect()
}

fn is_image_path(path: &Path) -> bool {
    path.is_absolute() && image::ImageFormat::from_path(path).is_ok()
}

fn pasted_image_paths(paste: &str) -> Option<Vec<PathBuf>> {
    let paste = paste.trim();
    let single = Path::new(paste);
    if is_image_path(single) && single.is_file() {
        return Some(vec![single.to_owned()]);
    }
    let lines: Vec<_> = paste.lines().map(|line| PathBuf::from(line.trim().trim_matches('"'))).collect();
    if lines.len() > 1 && lines.iter().all(|path| is_image_path(path) && path.is_file()) {
        return Some(lines);
    }
    let paths: Vec<PathBuf> = shlex::split(paste)?.into_iter().map(PathBuf::from).collect();
    if !paths.is_empty() && paths.iter().all(|p| is_image_path(p)) {
        Some(paths)
    } else {
        is_image_path(single).then(|| vec![single.to_owned()])
    }
}

#[cfg(test)]
#[path = "../../../unit/interactive/text_input_test.rs"]
mod tests;
