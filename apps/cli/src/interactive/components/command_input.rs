use iocraft::prelude::*;
use shoji::types::model::ModelSpecialization;
use unicode_width::UnicodeWidthStr;
use uzu::storage::DownloadPhase;

use crate::interactive::{
    components::{ApplicationState, InputType, Selector, SelectorItem, SelectorStyle, TextInput, TextInputFocus},
    flows::{Command, DeleteModelFlow},
    helpers::{
        HINT_COMMANDS, HINT_DECISION_QUESTION_EXAMPLES, HINT_DECISION_QUESTION_NOTES, HINT_DECISION_QUESTION_TITLE,
        HINT_DECISION_STATE_EXAMPLES, HINT_DECISION_STATE_NOTES, HINT_DECISION_STATE_TITLE, HINT_SEND,
        HINT_STORAGE_DELETE, HINT_STORAGE_PAUSE_RESUME, HintExample, SYMBOL_COMMAND, SYMBOL_INPUT,
    },
    sessions::decision::{is_question_mode, leave_question_mode},
    util::types_text,
};

const SAFE_PADDING: u16 = 3;

#[derive(Default, Props)]
pub struct CommandInputProps {
    pub disabled: bool,
    pub on_submit: Handler<String>,
}

#[component]
pub fn CommandInput(
    props: &mut CommandInputProps,
    mut hooks: Hooks,
) -> impl Into<AnyElement<'static>> {
    let disabled = props.disabled;
    let on_submit = props.on_submit.clone();

    let state = *hooks.use_context::<State<ApplicationState>>();
    let mut input = hooks.use_state(String::new);
    let mut value_override = hooks.use_state(|| None::<(u64, String)>);
    let mut override_rev = hooks.use_state(|| 0u64);
    let (width, _) = hooks.use_terminal_size();

    let input_text = input.read().clone();
    let available_commands = state.read().registry.commands();
    let model_loaded = state.read().model_state.is_some();
    let valid = filter_commands(&available_commands, &input_text, model_loaded);
    let commands_shown = !valid.is_empty();

    hooks.use_terminal_events(move |event| {
        let TerminalEvent::Key(KeyEvent {
            code,
            kind: KeyEventKind::Press,
            modifiers,
            ..
        }) = event
        else {
            return;
        };
        match code {
            // Ctrl+D offers to delete the model only on an empty prompt, as it ends input in a shell, so it never
            // drops a draft.
            KeyCode::Char('d') if !types_text(modifiers) && input.read().is_empty() => {
                let model = state.read().deletable_model().cloned();
                if let Some(model) = model {
                    let mut state = state;
                    state.write().flow = Some(Box::new(DeleteModelFlow {
                        model,
                    }));
                }
            },
            // Esc closes / command completion if active, or leaves decision question mode.
            KeyCode::Esc if !disabled => {
                if !input.read().is_empty() && commands_shown {
                    let mut state = state;
                    state.write().slash_palette_open = false;
                    let next_rev = override_rev.get() + 1;
                    override_rev.set(next_rev);
                    input.set(String::new());
                    value_override.set(Some((next_rev, String::new())));
                } else {
                    let mut state = state;
                    leave_question_mode(&mut state.write());
                }
            },
            _ => {},
        }
    });

    let can_delete_model = input_text.is_empty() && state.read().deletable_model().is_some();
    let focus = if disabled {
        TextInputFocus::Disabled
    } else if valid.is_empty() {
        TextInputFocus::Full
    } else {
        TextInputFocus::Minimal
    };

    let theme = state.read().theme().clone();
    let prompt_history = state.read().prompt_history.clone();
    let padding = theme.padding();
    let accent_color = theme.accent_color;
    let subtitle_color = theme.subtitle_color;
    let overlay_color = theme.overlay_color();
    let maximal_width = width
        .saturating_sub(UnicodeWidthStr::width(SYMBOL_INPUT) as u16)
        .saturating_sub(padding * 3)
        .saturating_sub(SAFE_PADDING)
        .max(8);

    let on_complete = Handler::from(move |completed: String| {
        let mut state = state;
        let mut override_rev = override_rev;
        let mut input = input;
        let mut value_override = value_override;
        state.write().slash_palette_open = false;
        let next_rev = override_rev.get() + 1;
        override_rev.set(next_rev);
        input.set(completed.clone());
        value_override.set(Some((next_rev, completed)));
    });

    let on_submit_input = on_submit.clone();

    element! {
        View(
            flex_direction: FlexDirection::Column,
            background_color: if disabled { Some(overlay_color) } else { None },
        ) {
            View(
                flex_direction: FlexDirection::Row,
                align_items: AlignItems::FlexStart,
                width: 100pct,
                column_gap: padding,
                border_color: if disabled { subtitle_color } else { accent_color },
                border_style: BorderStyle::Round,
                padding_left: padding,
                padding_right: padding,
            ) {
                Text(content: SYMBOL_INPUT, color: accent_color, weight: Weight::Bold)
                TextInput(
                    maximal_width: maximal_width,
                    focus: focus,
                    r#type: InputType::Text,
                    history: prompt_history,
                    value_override: value_override.read().clone(),
                    on_change: move |text: String| {
                        let completing = text.starts_with(SYMBOL_COMMAND) && !text.contains(char::is_whitespace);
                        let mut state = state;
                        if state.read().slash_palette_open != completing {
                            state.write().slash_palette_open = completing;
                        }
                        input.set(text);
                    },
                    on_submit: move |submitted: String| {
                        let mut state = state;
                        state.write().slash_palette_open = false;
                        on_submit_input(submitted);
                    },
                )
            }
            #(hint_component(valid, can_delete_model, state, on_submit, on_complete))
        }
    }
}

pub fn filter_commands(
    commands: &[Command],
    input: &str,
    model_loaded: bool,
) -> Vec<Command> {
    let Some(command_query) = input.strip_prefix(SYMBOL_COMMAND) else {
        return Vec::new();
    };
    if command_query.contains(char::is_whitespace) {
        return Vec::new();
    }
    let query_lower = command_query.to_ascii_lowercase();
    let mut prefix_matches = Vec::new();
    let mut fuzzy_matches = Vec::new();
    for command in commands {
        if command.requires_model && !model_loaded {
            continue;
        }
        let name_lower = command.name.to_ascii_lowercase();
        let desc_lower = command.description.to_ascii_lowercase();
        if name_lower.starts_with(&query_lower) {
            prefix_matches.push(command.clone());
        } else if name_lower.contains(&query_lower) || desc_lower.contains(&query_lower) {
            fuzzy_matches.push(command.clone());
        }
    }
    prefix_matches.extend(fuzzy_matches);
    prefix_matches
}

fn hint_component(
    commands: Vec<Command>,
    can_delete_model: bool,
    state: State<ApplicationState>,
    on_submit: Handler<String>,
    on_complete: Handler<String>,
) -> AnyElement<'static> {
    let mut hints = Vec::new();
    match state.read().model_state.as_ref() {
        Some(model_state) if model_state.model.is_downloadable() => {
            if !matches!(model_state.download_state.phase, DownloadPhase::Downloaded {}) {
                hints.push(HINT_STORAGE_PAUSE_RESUME.to_string());
            } else {
                hints.push(HINT_SEND.to_string());
            }
            if can_delete_model {
                hints.push(HINT_STORAGE_DELETE.to_string());
            }
        },
        _ => {
            hints.push(HINT_SEND.to_string());
        },
    }
    hints.push(HINT_COMMANDS.to_string());
    let is_decision_model = state
        .read()
        .model_state
        .as_ref()
        .is_some_and(|model_state| model_state.model.specializations.contains(&ModelSpecialization::Decision {}));

    if commands.is_empty() {
        return element! {
            View(flex_direction: FlexDirection::Column) {
                Text(
                    content: hints.join(" · "),
                    color: state.read().theme().subtitle_color,
                )
                #(is_decision_model.then(|| if is_question_mode(&state.read()) {
                    decision_guide_component(
                        state,
                        HINT_DECISION_QUESTION_TITLE,
                        HINT_DECISION_QUESTION_EXAMPLES,
                        HINT_DECISION_QUESTION_NOTES,
                    )
                } else {
                    decision_guide_component(
                        state,
                        HINT_DECISION_STATE_TITLE,
                        HINT_DECISION_STATE_EXAMPLES,
                        HINT_DECISION_STATE_NOTES,
                    )
                }))
            }
        }
        .into();
    }

    let items: Vec<SelectorItem> = commands
        .iter()
        .map(|command| SelectorItem {
            title: format!("/{}", command.name),
            description: Some(command.description.clone()),
            color: None,
        })
        .collect();
    let maximal_height = (items.len() as u16).min(7);
    let accent_color = state.read().theme().accent_color;
    let subtitle_color = state.read().theme().subtitle_color;
    let columns_padding = state.read().theme().padding_wide();
    let commands_for_tab = commands.clone();

    element! {
        Selector(
            items: items,
            style: SelectorStyle::Plain,
            maximal_height: maximal_height,
            accent_color: accent_color,
            subtitle_color: subtitle_color,
            columns_padding: columns_padding,
            on_submit: move |index: usize| {
                if let Some(command) = commands.get(index) {
                    on_submit(format!("{}{}", SYMBOL_COMMAND, command.name));
                }
            },
            on_tab: move |index: usize| {
                if let Some(command) = commands_for_tab.get(index) {
                    on_complete(format!("{}{} ", SYMBOL_COMMAND, command.name));
                }
            },
        )
    }
    .into()
}

fn decision_guide_component(
    state: State<ApplicationState>,
    title: &'static str,
    examples: &'static [HintExample],
    notes: &'static [&'static str],
) -> AnyElement<'static> {
    let theme = state.read().theme().clone();
    let label_width = examples.iter().map(|example| UnicodeWidthStr::width(example.label) as u16).max().unwrap_or(0);
    let lines_width = examples
        .iter()
        .flat_map(|example| example.lines.iter())
        .map(|line| UnicodeWidthStr::width(*line) as u16)
        .max()
        .unwrap_or(0);
    let rows: Vec<AnyElement<'static>> = examples
        .iter()
        .map(|example| {
            element! {
                View(flex_direction: FlexDirection::Row, column_gap: theme.padding_wide()) {
                    View(width: label_width) {
                        Text(content: example.label, color: theme.subtitle_color)
                    }
                    View(width: lines_width) {
                        Text(content: example.lines.join("\n"))
                    }
                    Text(content: example.note, color: theme.subtitle_color)
                }
            }
            .into()
        })
        .collect();

    element! {
        View(
            width: 100pct,
            flex_direction: FlexDirection::Column,
            row_gap: theme.padding(),
            border_style: BorderStyle::Single,
            border_color: theme.subtitle_color,
            padding_left: theme.padding(),
            padding_right: theme.padding(),
        ) {
            Text(content: title, weight: Weight::Bold)
            #(rows.into_iter())
            Text(content: notes.join("\n"), color: theme.subtitle_color)
        }
    }
    .into()
}
