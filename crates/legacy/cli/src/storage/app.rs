use std::{
    collections::HashMap,
    sync::{Arc, Mutex, PoisonError},
};

use crossterm::event::{KeyCode, KeyModifiers};
use futures_util::StreamExt;
use ratatui::widgets::ListState;
use shoji::types::model::{Model, ModelIdentifier};
use tokio::{sync::Mutex as TokioMutex, task::JoinHandle};
use uzu::{
    engine::{Engine, EngineError},
    storage::{DownloadPhase, DownloadState},
};

use super::{events::AppEvent, models::ModelOrganizer, sections::Section};

/// Holds a Model handle and its cached state for UI rendering
#[derive(Clone)]
pub struct ModelWithState {
    pub model: Model,
    pub state: DownloadState,
}

impl ModelWithState {
    /// Whether a download of the model was started and not finished.
    pub fn is_started(&self) -> bool {
        self.state.is_paused()
            || !matches!(self.state.phase, DownloadPhase::NotDownloaded {} | DownloadPhase::Downloaded {})
    }

    pub fn can_delete(&self) -> bool {
        self.state.downloaded_bytes > 0
    }
}

async fn catalog_models(engine: &Engine) -> Result<HashMap<ModelIdentifier, ModelWithState>, EngineError> {
    let models = engine.models_downloadable().await?;
    let mut states = engine.download_states().await?;
    Ok(models
        .into_iter()
        .map(|model| {
            let state = states.remove(&model.identifier).unwrap_or_default();
            (
                model.identifier.clone(),
                ModelWithState {
                    model,
                    state,
                },
            )
        })
        .collect())
}

pub struct App {
    pub engine: Arc<Engine>,
    pub models: Arc<TokioMutex<HashMap<ModelIdentifier, ModelWithState>>>,
    pub active_section: Section,
    pub list_states: HashMap<Section, ListState>,
    pub should_quit: bool,
    pending_delete: Option<ModelIdentifier>,
    registry_status: Arc<Mutex<Option<String>>>,
    state_listener_handle: Arc<TokioMutex<Option<JoinHandle<()>>>>,
    tokio_handle: tokio::runtime::Handle,
}

impl App {
    pub fn new(
        engine: Arc<Engine>,
        tokio_handle: tokio::runtime::Handle,
    ) -> Self {
        let mut list_states = HashMap::new();
        for section in Section::all() {
            list_states.insert(section, ListState::default());
        }

        Self {
            engine,
            models: Arc::default(),
            active_section: Section::Available,
            list_states,
            should_quit: false,
            pending_delete: None,
            registry_status: Arc::default(),
            state_listener_handle: Arc::new(TokioMutex::new(None)),
            tokio_handle,
        }
    }

    /// What to say about the model catalog, when it is not the registry server's current one.
    pub fn registry_status(&self) -> Option<String> {
        self.registry_status.lock().unwrap_or_else(PoisonError::into_inner).clone()
    }

    /// Spawn a background task that loads the models and listens to model state updates
    pub async fn spawn_state_listener(&mut self) {
        let models = Arc::clone(&self.models);
        let engine = Arc::clone(&self.engine);
        let registry_status = Arc::clone(&self.registry_status);
        let mut updates = self.engine.storage_subscribe();

        let handle = self.tokio_handle.spawn(async move {
            let status = crate::common::registry_status::registry_status(&engine).await;
            *registry_status.lock().unwrap_or_else(PoisonError::into_inner) = status;
            loop {
                // Subscribed before reading, so that no change falls between the two.
                if let Ok(snapshot) = catalog_models(&engine).await {
                    *models.lock().await = snapshot;
                }
                loop {
                    match updates.next().await {
                        Some(Ok((model_id, state))) => {
                            if let Some(model) = models.lock().await.get_mut(&model_id) {
                                model.state = state;
                            }
                        },
                        // Updates were missed: read every state again.
                        Some(Err(_)) => break,
                        None => return,
                    }
                }
            }
        });

        *self.state_listener_handle.lock().await = Some(handle);
    }

    pub async fn handle_event(
        &mut self,
        event: AppEvent,
    ) {
        let AppEvent::Key(key) = event else {
            return;
        };
        if key.code == KeyCode::Char('c') && key.modifiers.contains(KeyModifiers::CONTROL) {
            self.should_quit = true;
            return;
        }
        if let Some(identifier) = self.pending_delete.take() {
            match key.code {
                KeyCode::Char('y') if key.modifiers.is_empty() => self.delete(&identifier).await,
                // A held x repeats; only another key answers the prompt.
                KeyCode::Char('x') => self.pending_delete = Some(identifier),
                _ => {},
            }
            return;
        }
        if key.modifiers.intersects(KeyModifiers::CONTROL | KeyModifiers::ALT) {
            return;
        }
        match key.code {
            KeyCode::Char('q') | KeyCode::Esc => self.should_quit = true,
            KeyCode::Left => self.prev_section(),
            KeyCode::Right => self.next_section(),
            KeyCode::Up => self.previous_item().await,
            KeyCode::Down => self.next_item().await,
            KeyCode::Char('d') | KeyCode::Enter => self.download_or_resume_selected().await,
            KeyCode::Char('p') => self.pause_selected().await,
            KeyCode::Char('x') => self.request_delete().await,
            _ => {},
        }
    }

    fn next_section(&mut self) {
        self.active_section = self.active_section.next();
    }

    fn prev_section(&mut self) {
        self.active_section = self.active_section.prev();
    }

    async fn next_item(&mut self) {
        let section = self.active_section;
        let count = {
            let models = self.models.lock().await;
            ModelOrganizer::filter_for_section(&models, section).len()
        };

        if count == 0 {
            return;
        }

        if let Some(state) = self.list_states.get_mut(&section) {
            let i = state.selected().map_or(0, |i| {
                if i >= count - 1 {
                    count - 1
                } else {
                    i + 1
                }
            });
            state.select(Some(i));
        }
    }

    async fn previous_item(&mut self) {
        let section = self.active_section;
        let count = {
            let models = self.models.lock().await;
            ModelOrganizer::filter_for_section(&models, section).len()
        };

        if count == 0 {
            return;
        }

        if let Some(state) = self.list_states.get_mut(&section) {
            let i = state.selected().map_or(0, |i| {
                if i == 0 {
                    0
                } else {
                    i - 1
                }
            });
            state.select(Some(i));
        }
    }

    pub fn get_selected_model_id(
        &self,
        models: &HashMap<ModelIdentifier, ModelWithState>,
    ) -> Option<ModelIdentifier> {
        let state = self.list_states.get(&self.active_section)?;
        let selected_idx = state.selected()?;
        let section_models = ModelOrganizer::filter_for_section(models, self.active_section);
        section_models.get(selected_idx).map(|(id, _)| id.clone())
    }

    async fn download_or_resume_selected(&mut self) {
        let model_id = {
            let models = self.models.lock().await;
            self.get_selected_model_id(&models)
        };

        if let Some(id) = model_id {
            let models_guard = self.models.lock().await;
            if let Some(model_with_state) = models_guard.get(&id)
                && let Ok(downloader) = self.engine.downloader(&model_with_state.model)
            {
                let _ = downloader.start().await;
            }
        }
    }

    async fn pause_selected(&mut self) {
        let model_id = {
            let models = self.models.lock().await;
            self.get_selected_model_id(&models)
        };

        if let Some(id) = model_id {
            let models_guard = self.models.lock().await;
            if let Some(model_with_state) = models_guard.get(&id)
                && model_with_state.state.is_in_progress()
                && let Ok(downloader) = self.engine.downloader(&model_with_state.model)
            {
                let _ = downloader.stop().await;
            }
        }
    }

    async fn request_delete(&mut self) {
        let models = self.models.lock().await;
        self.pending_delete = self
            .get_selected_model_id(&models)
            .filter(|identifier| models.get(identifier).is_some_and(|model_with_state| model_with_state.can_delete()));
    }

    async fn delete(
        &self,
        identifier: &ModelIdentifier,
    ) {
        let model = self
            .models
            .lock()
            .await
            .get(identifier)
            .filter(|model| model.can_delete())
            .map(|model| model.model.clone());
        // Deletion waits for whoever is using the model, so it must not hold up the interface.
        if let Some(model) = model
            && let Ok(downloader) = self.engine.downloader(&model)
        {
            self.tokio_handle.spawn(async move {
                let _ = downloader.delete().await;
            });
        }
    }

    pub fn get_helpers(
        &self,
        models: &HashMap<ModelIdentifier, ModelWithState>,
    ) -> Vec<String> {
        if let Some(identifier) = &self.pending_delete {
            return vec![format!("Delete {identifier}? y: Delete"), "any other key: Keep".to_string()];
        }
        let mut helpers = vec!["←→: Switch section".to_string()];
        if let Some(model_with_state) = self.get_selected_model_id(models).and_then(|id| models.get(&id)) {
            helpers.insert(0, "↑↓: Navigate".to_string());
            match &model_with_state.state.phase {
                DownloadPhase::NotDownloaded {}
                | DownloadPhase::Error {
                    ..
                } => helpers.push(
                    if model_with_state.state.is_paused() {
                        "d/Enter: Resume"
                    } else {
                        "d/Enter: Download"
                    }
                    .to_string(),
                ),
                DownloadPhase::Downloading {} => helpers.push("p: Pause".to_string()),
                DownloadPhase::Waiting {} => {
                    helpers.push("Waiting for another engine to release the model".to_string());
                    helpers.push("p: Stop waiting".to_string());
                },
                DownloadPhase::Downloaded {} => {},
            }
            if model_with_state.can_delete() {
                helpers.push("x: Delete".to_string());
            }
        }
        helpers.push("q/Esc: Quit".to_string());
        helpers
    }
}
