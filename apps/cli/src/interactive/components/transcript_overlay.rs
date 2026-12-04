use iocraft::prelude::*;

use crate::interactive::components::{ApplicationState, HistoryCellType, TranscriptItem};

#[component]
pub fn TranscriptOverlay(mut hooks: Hooks) -> impl Into<AnyElement<'static>> {
    let state = *hooks.use_context::<State<ApplicationState>>();
    let theme = state.read().theme().clone();
    let (_, term_height) = hooks.use_terminal_size();
    let scroll_handle = hooks.use_ref_default::<ScrollViewHandle>();

    let lines = build_overlay_lines(&state.read().history);
    let total_lines = lines.len() as i32;

    hooks.use_terminal_events({
        let mut scroll_handle = scroll_handle;
        let mut state = state;
        move |event| {
            let TerminalEvent::Key(KeyEvent {
                code,
                kind,
                modifiers,
                ..
            }) = event
            else {
                return;
            };
            if kind != KeyEventKind::Press {
                return;
            }
            let viewport = scroll_handle.read().viewport_height().max(1) as i32;
            let offset = scroll_handle.read().scroll_offset();
            let max_offset = (total_lines - viewport).max(0);
            match code {
                KeyCode::Esc | KeyCode::Char('q') => {
                    state.write().transcript_overlay = false;
                },
                KeyCode::Char('t') if modifiers.contains(KeyModifiers::CONTROL) => {
                    state.write().transcript_overlay = false;
                },
                KeyCode::Up | KeyCode::Char('k') => {
                    scroll_handle.write().scroll_to((offset - 1).max(0));
                },
                KeyCode::Down | KeyCode::Char('j') => {
                    scroll_handle.write().scroll_to((offset + 1).min(max_offset));
                },
                KeyCode::PageUp => {
                    scroll_handle.write().scroll_to((offset - viewport).max(0));
                },
                KeyCode::PageDown => {
                    scroll_handle.write().scroll_to((offset + viewport).min(max_offset));
                },
                KeyCode::Char('u') if modifiers.contains(KeyModifiers::CONTROL) => {
                    scroll_handle.write().scroll_to((offset - viewport / 2).max(0));
                },
                KeyCode::Char('d') if modifiers.contains(KeyModifiers::CONTROL) => {
                    scroll_handle.write().scroll_to((offset + viewport / 2).min(max_offset));
                },
                KeyCode::Home => {
                    scroll_handle.write().scroll_to(0);
                },
                KeyCode::End => {
                    scroll_handle.write().scroll_to(max_offset);
                },
                _ => {},
            }
        }
    });

    let body_height = term_height.saturating_sub(6).max(6) as u32;

    element! {
        View(
            width: 100pct,
            height: 100pct,
            flex_direction: FlexDirection::Column,
            border_style: BorderStyle::Round,
            border_color: theme.accent_color,
            padding: 1,
        ) {
            View(flex_direction: FlexDirection::Row, justify_content: JustifyContent::SpaceBetween, margin_bottom: 1) {
                Text(content: "Transcript Overlay", weight: Weight::Bold, color: theme.accent_color)
                Text(content: "↑↓/j/k scroll · PgUp/PgDn page · Esc or Ctrl+T close", color: theme.subtitle_color)
            }
            View(height: body_height, flex_grow: 1.0f32) {
                ScrollView(
                    handle: Some(scroll_handle),
                    keyboard_scroll: Some(false),
                    scrollbar: Some(true),
                ) {
                    View(flex_direction: FlexDirection::Column, width: 100pct) {
                        #(lines.into_iter().map(|(text, color)| element! {
                            Text(content: text, color: color)
                        }))
                    }
                }
            }
        }
    }
}

fn build_overlay_lines(history: &[HistoryCellType]) -> Vec<(String, Option<Color>)> {
    if history.is_empty() {
        return vec![("No transcript messages yet.".to_string(), Some(Color::DarkGrey))];
    }
    let mut lines = Vec::new();
    for cell in history {
        match cell {
            HistoryCellType::Command {
                name,
            } => lines.push((format!("❯ /{name}"), Some(Color::Cyan))),
            HistoryCellType::CommandResult {
                result,
            } => lines.push((format!("└ {result}"), Some(Color::DarkGrey))),
            HistoryCellType::Request {
                text,
            } => {
                lines.push(("".to_string(), None));
                for line in text.lines() {
                    lines.push((format!("❯ {line}"), Some(Color::Blue)));
                }
            },
            HistoryCellType::ChatTranscript {
                items,
                ..
            } => {
                for item in items {
                    match item {
                        TranscriptItem::Thinking(reasoning) => {
                            lines.push(("[reasoning]".to_string(), Some(Color::DarkGrey)));
                            for line in reasoning.lines() {
                                lines.push((format!("  {line}"), Some(Color::DarkGrey)));
                            }
                        },
                        TranscriptItem::ToolCall {
                            name,
                            called,
                        } => {
                            let verb = if *called {
                                "called"
                            } else {
                                "calling"
                            };
                            lines.push((format!("* {verb} {name}"), Some(Color::Yellow)));
                        },
                        TranscriptItem::Text(text) => {
                            for line in text.lines() {
                                lines.push((line.to_string(), None));
                            }
                        },
                    }
                }
            },
            HistoryCellType::ClassificationOutput {
                ..
            } => lines.push(("[classification output]".to_string(), Some(Color::DarkGrey))),
            HistoryCellType::DecisionOutput {
                ..
            } => lines.push(("[decision output]".to_string(), Some(Color::DarkGrey))),
        }
    }
    lines
}
