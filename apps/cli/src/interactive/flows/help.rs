use iocraft::prelude::*;

use crate::interactive::{
    components::ApplicationState,
    flows::{Flow, FlowEvent},
};

pub struct HelpFlow;

impl Flow for HelpFlow {
    fn render(
        &self,
        on_event: Handler<FlowEvent>,
    ) -> AnyElement<'static> {
        element! { HelpView(on_event: on_event) }.into()
    }
}

#[derive(Default, Props)]
struct HelpViewProps {
    on_event: Handler<FlowEvent>,
}

const COMMAND_HELP: &[(&str, &str)] = &[
    ("/help", "Show commands and shortcuts"),
    ("/model [id]", "Browse or switch model"),
    ("/storage", "Manage downloaded models"),
    ("/settings", "Configure thinking effort & sampling"),
    ("/reasoning [mode|effort]", "Toggle or set expanded/collapsed/last/off or effort"),
    ("/system [prompt|clear]", "Inspect, set, or clear session system prompt"),
    ("/sessions", "List and resume saved chats"),
    ("/blocks", "Inspect and copy code blocks"),
    ("/copy [n]", "Copy block #n or last assistant reply"),
    ("/save [n] <path>", "Save block #n or chat markdown (use /save! to overwrite)"),
    ("/stats", "Show performance & runtime stats"),
    ("/new, /clear", "Start a new conversation"),
    ("/eject", "Unload active model session from memory"),
    ("/theme [name]", "Change CLI accent theme"),
    ("/exit, /quit", "Exit interactive session"),
];

const SHORTCUT_HELP: &[(&str, &str)] = &[
    ("Tab", "Expand/collapse reasoning · complete / command"),
    ("Ctrl+T", "Open/close scrollable transcript overlay"),
    ("Up / Down", "Navigate prompt history"),
    ("Ctrl+U", "Clear current input line"),
    ("Ctrl+P", "Pause or resume active model download"),
    ("Ctrl+D", "Delete active downloaded model"),
    ("Esc", "Stop generation or dismiss overlay/dialog"),
    ("Ctrl+C", "Stop generation or exit"),
];

#[component]
fn HelpView(
    props: &mut HelpViewProps,
    mut hooks: Hooks,
) -> impl Into<AnyElement<'static>> {
    let on_event = std::mem::take(&mut props.on_event);
    let state = *hooks.use_context::<State<ApplicationState>>();
    let theme = state.read().theme().clone();

    hooks.use_terminal_events(move |event| {
        let TerminalEvent::Key(KeyEvent {
            code,
            kind: KeyEventKind::Press,
            ..
        }) = event
        else {
            return;
        };
        if matches!(code, KeyCode::Esc | KeyCode::Enter | KeyCode::Char('q')) {
            on_event(FlowEvent::finish("Closed help"));
        }
    });

    element! {
        View(
            flex_direction: FlexDirection::Column,
            border_style: BorderStyle::Round,
            border_color: theme.subtitle_color,
            padding: 1,
        ) {
            Text(content: "Commands", weight: Weight::Bold, color: theme.accent_color)
            #(COMMAND_HELP.iter().map(|(cmd, desc)| element! {
                View(flex_direction: FlexDirection::Row, column_gap: 2u16) {
                    View(width: 26u16) {
                        Text(content: *cmd, weight: Weight::Bold)
                    }
                    Text(content: *desc, color: theme.subtitle_color)
                }
            }))
            View(height: 1u32)
            Text(content: "Shortcuts", weight: Weight::Bold, color: theme.accent_color)
            #(SHORTCUT_HELP.iter().map(|(key, desc)| element! {
                View(flex_direction: FlexDirection::Row, column_gap: 2u16) {
                    View(width: 26u16) {
                        Text(content: *key, weight: Weight::Bold)
                    }
                    Text(content: *desc, color: theme.subtitle_color)
                }
            }))
            View(height: 1u32)
            Text(content: "enter/esc/q to close", color: theme.subtitle_color)
        }
    }
}
