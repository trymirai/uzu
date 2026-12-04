mod blocks;
mod delete_model;
mod exit;
mod help;
mod model_families;
mod model_registries;
mod models;
mod registry;
mod sessions;
mod settings;
mod storage;
mod theme;

pub use blocks::BlocksFlow;
pub use delete_model::DeleteModelFlow;
pub use exit::ExitFlow;
pub use help::HelpFlow;
use iocraft::prelude::*;
pub use model_families::ModelFamiliesFlow;
pub use model_registries::ModelRegistriesFlow;
pub use models::ModelsFlow;
pub use registry::{Command, FlowRegistry};
pub use sessions::SessionsFlow;
pub use settings::SettingsFlow;
pub use storage::StorageFlow;
pub use theme::ThemeFlow;

pub struct FlowEvent {
    pub result: String,
    pub next_flow: Option<Box<dyn Flow>>,
}

impl FlowEvent {
    pub fn finish(result: impl Into<String>) -> Self {
        Self {
            result: result.into(),
            next_flow: None,
        }
    }

    pub fn transition(
        result: impl Into<String>,
        next: Box<dyn Flow>,
    ) -> Self {
        Self {
            result: result.into(),
            next_flow: Some(next),
        }
    }
}

pub trait Flow: Send + Sync {
    fn render(
        &self,
        on_event: Handler<FlowEvent>,
    ) -> AnyElement<'static>;
}
