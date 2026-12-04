use iocraft::prelude::*;
use uzu_app_core::ConversationSummary;

use crate::{
    common::cli_helpers::{format_timestamp_ms, open_conversation_store},
    interactive::{
        components::{ApplicationState, Loading, Selector, SelectorItem, SelectorStyle},
        flows::{Flow, FlowEvent},
    },
};

pub struct SessionsFlow;

impl Flow for SessionsFlow {
    fn render(
        &self,
        on_event: Handler<FlowEvent>,
    ) -> AnyElement<'static> {
        element! { SessionsView(on_event: on_event) }.into()
    }
}

#[derive(Default, Props)]
struct SessionsViewProps {
    on_event: Handler<FlowEvent>,
}

#[component]
fn SessionsView(
    props: &mut SessionsViewProps,
    mut hooks: Hooks,
) -> impl Into<AnyElement<'static>> {
    let on_event = std::mem::take(&mut props.on_event);
    let state = *hooks.use_context::<State<ApplicationState>>();
    let theme = state.read().theme().clone();
    let mut sessions_state = hooks.use_state(|| None::<Vec<ConversationSummary>>);
    let mut error_state = hooks.use_state(|| None::<String>);

    hooks.use_future(async move {
        match open_conversation_store().and_then(|store| store.list().map_err(Into::into)) {
            Ok(list) => sessions_state.set(Some(list)),
            Err(error) => {
                error_state.set(Some(error.to_string()));
                sessions_state.set(Some(Vec::new()));
            },
        }
    });

    if let Some(error) = error_state.read().clone() {
        return element! {
            Text(content: format!("Unable to load saved sessions: {error}"), color: Color::Red)
        }
        .into_any();
    }

    let list = sessions_state.read().clone().unwrap_or_default();
    let loaded = sessions_state.read().is_some();
    if loaded && list.is_empty() {
        return element! {
            View(flex_direction: FlexDirection::Column) {
                Text(content: "No saved conversations yet.", color: theme.subtitle_color)
                Text(content: "esc to close", color: theme.subtitle_color)
            }
        }
        .into_any();
    }

    let items: Vec<SelectorItem> = list
        .iter()
        .map(|summary| {
            let short_id: String = summary.id.chars().take(8).collect();
            let when = format_timestamp_ms(summary.updated_at_ms);
            let model = summary.model_name.as_deref().unwrap_or("unknown");
            SelectorItem {
                title: format!("{} [{}]", summary.title, short_id),
                description: Some(format!("{} msgs · {} · {}", summary.message_count, model, when)),
                color: None,
            }
        })
        .collect();
    let height = (items.len() as u16).clamp(1, 8);

    element! {
        Loading(loaded: loaded) {
            Selector(
                items: items,
                style: SelectorStyle::WithIcon,
                maximal_height: height,
                accent_color: theme.accent_color,
                subtitle_color: theme.subtitle_color,
                columns_padding: theme.padding_wide(),
                on_submit: move |index: usize| {
                    let Some(summary) = list.get(index) else {
                        return;
                    };
                    let outcome =
                        match open_conversation_store().and_then(|store| store.get(&summary.id).map_err(Into::into)) {
                        Ok(Some(record)) => {
                            let label = format!("Resumed '{}' [{}]", record.title, record.id.chars().take(8).collect::<String>());
                            let mut state = state;
                            state.write().load_conversation(record);
                            label
                        },
                        Ok(None) => format!("Session {} no longer exists", summary.id),
                        Err(error) => format!("Failed to load session: {error}"),
                    };
                    on_event(FlowEvent::finish(outcome));
                },
            )
        }
    }
    .into_any()
}
