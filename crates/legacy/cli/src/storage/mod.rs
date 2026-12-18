mod app;
mod events;
mod models;
mod sections;
mod ui;

use std::{io, sync::Arc};

use anyhow::Result;
use clap::ValueEnum;
use ratatui::Terminal;
use uzu::{
    engine::{Engine, EngineConfig},
    storage::DownloadManagerType,
};

use self::{app::App, events::EventHandler};

#[derive(Debug, Clone, Copy, ValueEnum)]
pub(crate) enum DownloadManagerCliType {
    #[cfg(target_vendor = "apple")]
    Native,
    Universal,
}

impl Default for DownloadManagerCliType {
    fn default() -> Self {
        DownloadManagerType::default().into()
    }
}

impl From<DownloadManagerType> for DownloadManagerCliType {
    fn from(download_manager_type: DownloadManagerType) -> Self {
        match download_manager_type {
            #[cfg(target_vendor = "apple")]
            DownloadManagerType::Native => Self::Native,
            DownloadManagerType::Universal => Self::Universal,
        }
    }
}

impl From<DownloadManagerCliType> for DownloadManagerType {
    fn from(download_manager_type: DownloadManagerCliType) -> Self {
        match download_manager_type {
            #[cfg(target_vendor = "apple")]
            DownloadManagerCliType::Native => Self::Native,
            DownloadManagerCliType::Universal => Self::Universal,
        }
    }
}

pub(crate) async fn run(download_manager: DownloadManagerCliType) -> Result<()> {
    dotenvy::dotenv().ok();
    let runtime = tokio::runtime::Handle::current();
    let config = EngineConfig::from_env().with_download_manager_type(download_manager.into());
    let engine = Arc::new(Engine::new(config).await?);

    // Setup terminal
    let mut terminal = ratatui::try_init()?;

    // Create app and event handler
    let app = App::new(engine.clone(), runtime);
    let event_handler = EventHandler::new();

    // Run app
    let res = run_app(&mut terminal, app, event_handler).await;

    ratatui::try_restore()?;
    crate::common::shutdown::stop_downloads(&engine).await;

    if let Err(error) = res {
        tracing::error!("Application error: {error:?}");
    }

    Ok(())
}

async fn run_app<B: ratatui::backend::Backend>(
    terminal: &mut Terminal<B>,
    mut app: App,
    mut event_handler: EventHandler,
) -> io::Result<()> {
    // Spawn model state listener
    app.spawn_state_listener().await;

    loop {
        terminal.draw(|f| ui::draw(f, &mut app)).map_err(|error| io::Error::other(error.to_string()))?;

        if app.should_quit {
            break;
        }

        // Handle events
        if event_handler.poll_event().await?
            && let Some(event) = event_handler.next_event()
        {
            app.handle_event(event).await;
        }

        // Small delay to reduce CPU usage
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    }

    Ok(())
}

/// Verifies every model that has files on disk, one line per model.
pub(crate) async fn run_verify() -> Result<()> {
    use std::io::Write;

    dotenvy::dotenv().ok();
    let engine = Engine::new(EngineConfig::from_env()).await?;
    if let Some(status) = crate::common::registry_status::registry_status(&engine).await {
        eprintln!("{status}");
    }
    let mut damaged = 0;
    for model in engine.models_downloadable().await? {
        let downloader = engine.downloader(&model)?;
        if downloader.state().await?.downloaded_bytes == 0 {
            continue;
        }
        print!("{} ... ", model.identifier);
        io::stdout().flush()?;
        let removed = downloader.verify().await?;
        if removed.is_empty() {
            println!("ok");
        } else {
            damaged += 1;
            println!("removed {}", removed.join(", "));
        }
    }
    if damaged > 0 {
        anyhow::bail!(
            "{damaged} models had files that were not what was downloaded. Download them again to restore them."
        );
    }
    Ok(())
}
