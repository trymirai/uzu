use comfy_table::{ContentArrangement, Table, presets::UTF8_FULL};
use shoji::types::basic::ReasoningEffort;
use uzu::engine::{Engine, EngineConfig};

use crate::{
    common::{registry_status::registry_status, shutdown::stop_downloads},
    interactive::app::CliApplication,
};

mod app;
mod components;
mod flows;
mod helpers;
mod keyboard_enhancement;
mod non_interactive;
mod sampling;
mod sessions;
mod util;

pub use non_interactive::run_non_interactive;

const APP_IDENTIFIER: &str = "com.trymirai.cli";

pub async fn run_interactive(
    model: Option<String>,
    reasoning_effort: Option<ReasoningEffort>,
    seed: Option<i64>,
    no_tools: bool,
) -> anyhow::Result<()> {
    let engine_config = EngineConfig::from_env();
    let application = CliApplication::create(engine_config).await?;
    let result = application.run_with_model(model, reasoning_effort, seed, no_tools).await;
    stop_downloads(application.engine()).await;
    Ok(result?)
}

pub async fn run_list_models() -> anyhow::Result<()> {
    let engine_config = EngineConfig::from_env();
    let engine = Engine::new(engine_config).await?;
    if let Some(status) = registry_status(&engine).await {
        eprintln!("{status}");
    }
    let models = engine.models().await?;
    if models.is_empty() {
        return Err(anyhow::anyhow!("No models to run"));
    }

    let mut table = Table::new();
    table
        .load_style(UTF8_FULL.with_rounded_corners().with_solid_inner_borders())
        .set_content_arrangement(ContentArrangement::Dynamic)
        .set_header(vec!["Name", "ID"]);
    for model in &models {
        table.add_row(vec![model.name(), model.identifier.clone()]);
    }
    println!("{table}");

    Ok(())
}
