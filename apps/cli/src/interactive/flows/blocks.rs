use iocraft::prelude::*;

use crate::{
    common::cli_helpers::{copy_to_clipboard, extract_code_blocks},
    interactive::{
        components::{ApplicationState, Selector, SelectorItem, SelectorStyle},
        flows::{Flow, FlowEvent},
    },
};

pub struct BlocksFlow;

impl Flow for BlocksFlow {
    fn render(
        &self,
        on_event: Handler<FlowEvent>,
    ) -> AnyElement<'static> {
        element! { BlocksView(on_event: on_event) }.into()
    }
}

#[derive(Default, Props)]
struct BlocksViewProps {
    on_event: Handler<FlowEvent>,
}

#[component]
fn BlocksView(
    props: &mut BlocksViewProps,
    hooks: Hooks,
) -> impl Into<AnyElement<'static>> {
    let on_event = std::mem::take(&mut props.on_event);
    let state = hooks.use_context::<State<ApplicationState>>();
    let theme = state.read().theme().clone();
    let blocks = extract_code_blocks(&state.read().history);

    if blocks.is_empty() {
        return element! {
            View(flex_direction: FlexDirection::Column) {
                Text(content: "No fenced code blocks in this conversation.", color: theme.subtitle_color)
                Text(content: "esc to close", color: theme.subtitle_color)
            }
        }
        .into_any();
    }

    let items: Vec<SelectorItem> = blocks
        .iter()
        .map(|entry| SelectorItem {
            title: format!("[#{}] {}", entry.index, entry.language),
            description: Some(entry.preview.clone()),
            color: None,
        })
        .collect();
    let height = (items.len() as u16).clamp(1, 8);

    element! {
        View(flex_direction: FlexDirection::Column) {
            Text(content: "Code blocks (enter to copy)", weight: Weight::Bold, color: theme.accent_color)
            Selector(
                items: items,
                style: SelectorStyle::Plain,
                maximal_height: height,
                accent_color: theme.accent_color,
                subtitle_color: theme.subtitle_color,
                columns_padding: theme.padding_wide(),
                on_submit: move |index: usize| {
                    let Some(entry) = blocks.get(index) else {
                        return;
                    };
                    let lines = entry.code.lines().count();
                    let result = match copy_to_clipboard(&entry.code) {
                        Ok(()) => format!("Copied block #{} ({}, {lines} lines)", entry.index, entry.language),
                        Err(error) => format!("Failed to copy block #{}: {error}", entry.index),
                    };
                    on_event(FlowEvent::finish(result));
                },
            )
        }
    }
    .into_any()
}
