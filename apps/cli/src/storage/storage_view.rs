use std::{collections::HashMap, sync::Arc};

use iocraft::prelude::*;
use shoji::types::model::{Model, ModelIdentifier};
use tokio_stream::StreamExt;
use uzu::{
    engine::Engine,
    storage::{DownloadPhase, DownloadState},
};
use uzu_app_core::format_bytes;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StorageColumn {
    Local,
    Downloading,
    Available,
}

impl StorageColumn {
    const ALL: [Self; 3] = [Self::Local, Self::Downloading, Self::Available];

    fn title(self) -> &'static str {
        match self {
            Self::Local => "Local",
            Self::Downloading => "Downloading",
            Self::Available => "Available",
        }
    }

    fn shift(
        self,
        delta: isize,
    ) -> Self {
        let index = Self::ALL.iter().position(|column| *column == self).unwrap_or(0) as isize;
        let next = (index + delta).rem_euclid(Self::ALL.len() as isize) as usize;
        Self::ALL[next]
    }
}

#[derive(Default, Props)]
pub struct StorageViewProps {
    pub engine: Option<Arc<Engine>>,
    pub on_close: Option<Handler<()>>,
}

struct StorageEntry {
    model: Model,
    state: DownloadState,
}

fn classify_column(state: &DownloadState) -> StorageColumn {
    match state.phase {
        DownloadPhase::Downloaded {} => StorageColumn::Local,
        DownloadPhase::NotDownloaded {} => StorageColumn::Available,
        DownloadPhase::Initializing {}
        | DownloadPhase::Downloading {}
        | DownloadPhase::Paused {}
        | DownloadPhase::Locked {
            ..
        }
        | DownloadPhase::Error {
            ..
        } => StorageColumn::Downloading,
    }
}

fn entry_description(
    column: StorageColumn,
    state: &DownloadState,
) -> String {
    let total = if state.total_bytes > 0 {
        format_bytes(state.total_bytes as u64)
    } else {
        "-".to_string()
    };
    let downloaded = format_bytes(state.downloaded_bytes.max(0) as u64);
    match column {
        StorageColumn::Local => total,
        StorageColumn::Available => total,
        StorageColumn::Downloading => match &state.phase {
            DownloadPhase::Downloading {} => {
                let pct = (state.progress() * 100.0).round() as u32;
                format!("{pct}% · {downloaded}/{total}")
            },
            DownloadPhase::Paused {} => format!("Paused · {downloaded}/{total}"),
            DownloadPhase::Initializing {} => "Initializing".to_string(),
            DownloadPhase::Locked {
                ..
            } => format!("Locked · {downloaded}/{total}"),
            DownloadPhase::Error {
                message,
            } => format!("Error: {message}"),
            DownloadPhase::Downloaded {} | DownloadPhase::NotDownloaded {} => state.name(),
        },
    }
}

fn entries_for_column<'a>(
    models: &'a [Model],
    states: &'a HashMap<ModelIdentifier, DownloadState>,
    column: StorageColumn,
) -> Vec<StorageEntry> {
    let mut entries: Vec<StorageEntry> = models
        .iter()
        .filter(|model| model.is_downloadable())
        .filter_map(|model| {
            let state = states.get(&model.identifier).cloned().unwrap_or_default();
            (classify_column(&state) == column).then(|| StorageEntry {
                model: model.clone(),
                state,
            })
        })
        .collect();
    entries.sort_by_key(|left| left.model.name());
    entries
}

#[component]
pub fn StorageView(
    props: &StorageViewProps,
    mut hooks: Hooks,
) -> impl Into<AnyElement<'static>> {
    let engine = props.engine.clone().expect("StorageView requires an engine");
    let on_close = props.on_close.clone();
    let mut system = hooks.use_context_mut::<SystemContext>();
    let (_, term_height) = hooks.use_terminal_size();

    let mut models_state = hooks.use_state(|| None::<Vec<Model>>);
    let mut states_map = hooks.use_state(HashMap::<ModelIdentifier, DownloadState>::new);
    let mut active_column = hooks.use_state(|| StorageColumn::Local);
    let mut row_indices = hooks.use_state(|| [0usize; 3]);
    let mut confirm_delete = hooks.use_state(|| None::<Model>);
    let mut status_message = hooks.use_state(String::new);
    let mut should_exit = hooks.use_state(|| false);
    if should_exit.get() {
        system.exit();
    }

    hooks.use_future({
        let engine = engine.clone();
        async move {
            let mut catalog_updates = engine.catalog_subscribe();
            let mut storage_updates = engine.storage_subscribe();
            loop {
                let models = engine.models().await.unwrap_or_default();
                let download_states = engine.download_states().await;
                models_state.set(Some(models));
                states_map.set(download_states);
                loop {
                    tokio::select! {
                        update = catalog_updates.next() => {
                            if update.is_none() {
                                return;
                            }
                            break;
                        },
                        update = storage_updates.next() => {
                            match update {
                                Some(Ok((identifier, download_state))) => {
                                    states_map.write().insert(identifier, download_state);
                                },
                                Some(Err(_)) => break,
                                None => return,
                            }
                        },
                    }
                }
            }
        }
    });

    let toggle_action = hooks.use_async_handler({
        let engine = engine.clone();
        move |model: Model| {
            let engine = engine.clone();
            async move {
                let downloader = engine.downloader(&model);
                let Some(current) = downloader.state().await else {
                    return;
                };
                let outcome = match current.phase {
                    DownloadPhase::Downloading {} => downloader.pause().await,
                    DownloadPhase::Paused {}
                    | DownloadPhase::NotDownloaded {}
                    | DownloadPhase::Locked {
                        ..
                    }
                    | DownloadPhase::Error {
                        ..
                    } => downloader.resume().await,
                    DownloadPhase::Initializing {} | DownloadPhase::Downloaded {} => Ok(()),
                };
                if let Err(err) = outcome {
                    status_message.set(format!("Action failed for {}: {err}", model.name()));
                } else {
                    status_message.set(String::new());
                }
            }
        }
    });

    let delete_action = hooks.use_async_handler({
        let engine = engine.clone();
        move |model: Model| {
            let engine = engine.clone();
            async move {
                let name = model.name();
                match engine.downloader(&model).delete().await {
                    Ok(()) => status_message.set(format!("Deleted {name}")),
                    Err(err) => status_message.set(format!("Delete failed for {name}: {err}")),
                }
            }
        }
    });

    let models_snapshot = models_state.read().clone();
    let states_snapshot = states_map.read().clone();
    let columns = [
        entries_for_column(models_snapshot.as_deref().unwrap_or(&[]), &states_snapshot, StorageColumn::Local),
        entries_for_column(models_snapshot.as_deref().unwrap_or(&[]), &states_snapshot, StorageColumn::Downloading),
        entries_for_column(models_snapshot.as_deref().unwrap_or(&[]), &states_snapshot, StorageColumn::Available),
    ];

    let active_col = active_column.get();
    let active_col_idx = match active_col {
        StorageColumn::Local => 0,
        StorageColumn::Downloading => 1,
        StorageColumn::Available => 2,
    };
    let active_entries = &columns[active_col_idx];
    let selected_idx = row_indices.get()[active_col_idx].min(active_entries.len().saturating_sub(1));
    let selected_model = active_entries.get(selected_idx).map(|entry| (entry.model.clone(), entry.state.clone()));

    let col_lengths = [columns[0].len(), columns[1].len(), columns[2].len()];
    hooks.use_terminal_events(move |event| {
        let TerminalEvent::Key(KeyEvent {
            code,
            kind,
            ..
        }) = event
        else {
            return;
        };
        if kind != KeyEventKind::Press {
            return;
        }

        let pending_delete = confirm_delete.read().clone();
        if let Some(pending) = pending_delete {
            match code {
                KeyCode::Char('y') | KeyCode::Char('Y') | KeyCode::Enter => {
                    confirm_delete.set(None);
                    delete_action(pending);
                },
                KeyCode::Char('n') | KeyCode::Char('N') | KeyCode::Esc => {
                    confirm_delete.set(None);
                    status_message.set("Delete canceled".to_string());
                },
                _ => {},
            }
            return;
        }

        match code {
            KeyCode::Char('q') | KeyCode::Esc => {
                if let Some(ref close) = on_close {
                    close(());
                } else {
                    should_exit.set(true);
                }
            },
            KeyCode::Left | KeyCode::Char('h') | KeyCode::BackTab => {
                active_column.set(active_col.shift(-1));
            },
            KeyCode::Right | KeyCode::Char('l') | KeyCode::Tab => {
                active_column.set(active_col.shift(1));
            },
            KeyCode::Up | KeyCode::Char('k') => {
                let len = col_lengths[active_col_idx];
                if len > 0 {
                    let mut next = row_indices.get();
                    next[active_col_idx] = next[active_col_idx].min(len - 1).saturating_sub(1);
                    row_indices.set(next);
                }
            },
            KeyCode::Down | KeyCode::Char('j') => {
                let len = col_lengths[active_col_idx];
                if len > 0 {
                    let mut next = row_indices.get();
                    next[active_col_idx] = (next[active_col_idx] + 1).min(len - 1);
                    row_indices.set(next);
                }
            },
            KeyCode::Enter | KeyCode::Char(' ') => {
                if let Some((model, _)) = selected_model.clone() {
                    toggle_action(model);
                }
            },
            KeyCode::Char('d') | KeyCode::Backspace | KeyCode::Delete => {
                if let Some((model, state)) = selected_model.clone()
                    && state.can_delete()
                {
                    confirm_delete.set(Some(model));
                }
            },
            _ => {},
        }
    });

    let max_visible = term_height.saturating_sub(8).max(4) as usize;
    let indices = row_indices.get();
    let delete_prompt = confirm_delete.read().as_ref().map(|model| format!("Delete {}? [y/n]", model.name()));
    let footer_status = delete_prompt.unwrap_or_else(|| status_message.read().clone());

    element! {
        View(
            flex_direction: FlexDirection::Column,
            width: 100pct,
            height: 100pct,
            padding: 1,
        ) {
            View(flex_direction: FlexDirection::Row, justify_content: JustifyContent::SpaceBetween, margin_bottom: 1) {
                Text(content: "Uzu Model Storage", weight: Weight::Bold, color: Color::Cyan)
                Text(
                    content: if models_snapshot.is_none() { "Loading catalog..." } else { "" },
                    color: Color::DarkGrey,
                )
            }
            View(flex_direction: FlexDirection::Row, flex_grow: 1.0f32, column_gap: 1u16) {
                #(StorageColumn::ALL.into_iter().enumerate().map(|(col_idx, column)| {
                    let entries = &columns[col_idx];
                    let is_active = column == active_col;
                    let selected = indices[col_idx].min(entries.len().saturating_sub(1));
                    let start = selected.saturating_sub(max_visible.saturating_sub(1));
                    let visible = entries.iter().enumerate().skip(start).take(max_visible);
                    element! {
                        View(
                            key: column.title(),
                            flex_direction: FlexDirection::Column,
                            flex_grow: 1.0f32,
                            border_style: BorderStyle::Round,
                            border_color: if is_active { Color::Cyan } else { Color::DarkGrey },
                            padding: 1,
                        ) {
                            Text(
                                content: format!("{} ({})", column.title(), entries.len()),
                                weight: Weight::Bold,
                                color: if is_active { Color::Cyan } else { Color::White },
                            )
                            View(height: 1u32)
                            #((entries.is_empty()).then(|| element! {
                                Text(content: "No models", color: Color::DarkGrey)
                            }))
                            #(visible.map(|(row_idx, entry)| {
                                let is_selected = is_active && row_idx == selected;
                                let prefix = if is_selected { "> " } else { "  " };
                                element! {
                                    View(key: entry.model.identifier.clone(), flex_direction: FlexDirection::Column, margin_bottom: 1) {
                                        Text(
                                            content: format!("{prefix}{}", entry.model.name()),
                                            color: if is_selected { Color::Cyan } else { Color::White },
                                            weight: if is_selected { Weight::Bold } else { Weight::Normal },
                                        )
                                        Text(
                                            content: format!("  {}", entry_description(column, &entry.state)),
                                            color: Color::DarkGrey,
                                        )
                                    }
                                }
                            }))
                        }
                    }
                }))
            }
            View(margin_top: 1, flex_direction: FlexDirection::Row, justify_content: JustifyContent::SpaceBetween) {
                Text(
                    content: "←→ switch column · ↑↓ select · enter/space download/pause · d delete · q quit",
                    color: Color::DarkGrey,
                )
                Text(content: footer_status, color: Color::Yellow)
            }
        }
    }
}

pub async fn run_storage_tui(engine: Arc<Engine>) -> anyhow::Result<()> {
    element! { StorageView(engine: engine) }.render_loop().fullscreen().await?;
    Ok(())
}

#[cfg(test)]
#[path = "../../unit/storage/ui_test.rs"]
mod tests;
