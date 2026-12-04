use std::sync::Arc;

use iocraft::prelude::*;

use crate::{
    interactive::{
        components::ApplicationState,
        flows::{Flow, FlowEvent},
    },
    storage::StorageView,
};

pub struct StorageFlow;

impl Flow for StorageFlow {
    fn render(
        &self,
        on_event: Handler<FlowEvent>,
    ) -> AnyElement<'static> {
        element! { StorageFlowView(on_event: on_event) }.into()
    }
}

#[derive(Default, Props)]
struct StorageFlowViewProps {
    on_event: Handler<FlowEvent>,
}

#[component]
fn StorageFlowView(
    props: &mut StorageFlowViewProps,
    hooks: Hooks,
) -> impl Into<AnyElement<'static>> {
    let on_event = std::mem::take(&mut props.on_event);
    let state = hooks.use_context::<State<ApplicationState>>();
    let engine = Arc::new(state.read().engine.clone());
    let close_handler = Handler::from(move |()| {
        on_event(FlowEvent::finish("Closed storage view"));
    });
    element! {
        StorageView(engine: Some(engine), on_close: Some(close_handler))
    }
}
