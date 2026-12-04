use std::{
    fs,
    io::Write,
    path::Path,
    process::{Command, Stdio},
};

use anyhow::{Context, Result, bail};
use comfy_table::{ContentArrangement, Table, presets::UTF8_FULL};
use jiff::Timestamp;
use shoji::types::{basic::Grammar, model::Model};
use tokio_stream::StreamExt;
use uzu::engine::{Engine, EngineConfig};
use uzu_app_core::{
    AppLogger, AppPathOverrides, AppPaths, ConversationRecord, ConversationStore, MarkdownBlock, MessageSender,
    MessageVersionRecord, SettingsStore, StoredMessage, format_bytes, parse_markdown, serialize_to_markdown,
};
use uzu_engine::{VERSION, backends::selected_backend};

use crate::interactive::components::{HistoryCellType, TranscriptItem};

#[derive(Debug, Clone)]
pub struct CodeBlockEntry {
    pub index: usize,
    pub language: String,
    pub code: String,
    pub preview: String,
}

pub fn load_default_model_identifier() -> Option<String> {
    let paths = AppPaths::resolve(AppPathOverrides::default()).ok()?;
    let logger = AppLogger::from_paths(&paths);
    let settings = SettingsStore::new(paths.settings_path, logger).load().ok()?;
    settings.default_model_repo_id
}

pub fn load_global_instructions() -> Option<String> {
    let paths = AppPaths::resolve(AppPathOverrides::default()).ok()?;
    let logger = AppLogger::from_paths(&paths);
    let settings = SettingsStore::new(paths.settings_path, logger).load().ok()?;
    let trimmed = settings.global_instructions.trim();
    (!trimmed.is_empty()).then(|| trimmed.to_string())
}

pub fn open_conversation_store() -> Result<ConversationStore> {
    let paths = AppPaths::resolve(AppPathOverrides::default())?;
    paths.ensure_directories()?;
    let logger = AppLogger::from_paths(&paths);
    let settings = SettingsStore::new(paths.settings_path.clone(), logger);
    let store = ConversationStore::from_paths(&paths);
    store.migrate_legacy_if_needed(&settings)?;
    Ok(store)
}

pub fn resolve_grammar_from_args(
    schema_arg: Option<&str>,
    json_mode: bool,
) -> Result<Option<Grammar>> {
    if let Some(raw_or_path) = schema_arg {
        let path = Path::new(raw_or_path);
        let schema_text = if path.is_file() {
            fs::read_to_string(path).with_context(|| format!("Failed to read schema file {}", path.display()))?
        } else {
            raw_or_path.to_string()
        };
        let value: serde_json::Value =
            serde_json::from_str(&schema_text).context("Schema must be valid JSON or a path to a JSON schema file")?;
        jsonschema::validator_for(&value)
            .map_err(|error| anyhow::anyhow!("Invalid JSON Schema for --schema: {error}"))?;
        let canonical = serde_json::to_string(&value)?;
        return Ok(Some(Grammar::JsonSchema {
            schema: canonical,
        }));
    }
    if json_mode {
        return Ok(Some(Grammar::JsonAny {}));
    }
    Ok(None)
}

pub fn find_resume_conversation(
    store: &ConversationStore,
    target: &str,
) -> Result<Option<ConversationRecord>> {
    let summaries = store.list()?;
    if summaries.is_empty() {
        return Ok(None);
    }
    let matched_id = if target == "latest" {
        summaries.first().map(|summary| summary.id.clone())
    } else {
        summaries
            .iter()
            .find(|summary| summary.id == target || summary.id.starts_with(target))
            .map(|summary| summary.id.clone())
    };
    let Some(id) = matched_id else {
        return Ok(None);
    };
    Ok(store.get(&id)?)
}

pub fn run_list_sessions() -> Result<()> {
    let store = open_conversation_store()?;
    let summaries = store.list()?;
    if summaries.is_empty() {
        println!("No saved conversations.");
        return Ok(());
    }

    let mut table = Table::new();
    table
        .load_style(UTF8_FULL.with_rounded_corners().with_solid_inner_borders())
        .set_content_arrangement(ContentArrangement::Dynamic)
        .set_header(vec!["ID", "Title", "Model", "Messages", "Updated"]);

    for summary in summaries {
        let short_id: String = summary.id.chars().take(8).collect();
        let updated = format_timestamp_ms(summary.updated_at_ms);
        let model = summary.model_name.or(summary.model_repo_id).unwrap_or_else(|| "-".to_string());
        table.add_row(vec![short_id, summary.title, model, summary.message_count.to_string(), updated]);
    }
    println!("{table}");
    Ok(())
}

pub async fn run_available() -> Result<()> {
    let paths = AppPaths::resolve(AppPathOverrides::default()).ok();
    let default_model = load_default_model_identifier();
    let engine = Engine::new(EngineConfig::from_env()).await?;
    let mut updates = engine.catalog_subscribe();
    while engine.catalog_is_refreshing() {
        if updates.next().await.is_none() {
            break;
        }
    }
    let models = engine.models().await?;
    let states = engine.download_states().await;

    let downloaded: Vec<(&Model, u64)> = models
        .iter()
        .filter_map(|model| {
            let state = states.get(&model.identifier)?;
            matches!(state.phase, uzu::storage::DownloadPhase::Downloaded {})
                .then_some((model, state.total_bytes.max(0) as u64))
        })
        .collect();

    println!("Uzu v{} · {} backend", VERSION, selected_backend());
    if let Some(paths) = paths {
        println!("Data dir:  {}", paths.data_dir.display());
        println!("Cache dir: {}", paths.cache_dir.display());
    }
    println!("Default:   {}", default_model.as_deref().unwrap_or("(none configured)"));
    println!("Catalog:   {} models ({} downloaded locally)", models.len(), downloaded.len());

    if !downloaded.is_empty() {
        println!();
        let mut table = Table::new();
        table
            .load_style(UTF8_FULL.with_rounded_corners().with_solid_inner_borders())
            .set_content_arrangement(ContentArrangement::Dynamic)
            .set_header(vec!["Downloaded Model", "ID", "Size"]);
        for (model, bytes) in downloaded {
            let size = if bytes > 0 {
                format_bytes(bytes)
            } else {
                "-".to_string()
            };
            table.add_row(vec![model.name(), model.identifier.clone(), size]);
        }
        println!("{table}");
    }
    Ok(())
}

pub fn format_timestamp_ms(ms: i64) -> String {
    Timestamp::from_millisecond(ms)
        .map(|ts| ts.strftime("%Y-%m-%d %H:%M").to_string())
        .unwrap_or_else(|_| ms.to_string())
}

pub fn extract_code_blocks(history: &[HistoryCellType]) -> Vec<CodeBlockEntry> {
    let mut blocks = Vec::new();
    for cell in history {
        let HistoryCellType::ChatTranscript {
            items,
            ..
        } = cell
        else {
            continue;
        };
        for item in items {
            let TranscriptItem::Text(text) = item else {
                continue;
            };
            let doc = parse_markdown(text);
            for block in doc.blocks {
                if let MarkdownBlock::CodeBlock {
                    language,
                    code,
                    ..
                } = block
                {
                    let index = blocks.len() + 1;
                    let lang = language.filter(|value| !value.trim().is_empty()).unwrap_or_else(|| "text".to_string());
                    let first_line = code.lines().find(|line| !line.trim().is_empty()).unwrap_or("").trim();
                    let preview: String = first_line.chars().take(52).collect();
                    blocks.push(CodeBlockEntry {
                        index,
                        language: lang,
                        code,
                        preview,
                    });
                }
            }
        }
    }
    blocks
}

pub fn latest_assistant_text(history: &[HistoryCellType]) -> Option<String> {
    history.iter().rev().find_map(|cell| {
        let HistoryCellType::ChatTranscript {
            items,
            ..
        } = cell
        else {
            return None;
        };
        let parts: Vec<&str> = items
            .iter()
            .filter_map(|item| match item {
                TranscriptItem::Text(text) if !text.is_empty() => Some(text.as_str()),
                _ => None,
            })
            .collect();
        (!parts.is_empty()).then(|| parts.join("\n"))
    })
}

pub fn build_markdown_transcript(
    history: &[HistoryCellType],
    title: Option<&str>,
    model_name: Option<&str>,
    model_repo_id: Option<&str>,
) -> String {
    let mut messages = Vec::new();
    let now = Timestamp::now().as_millisecond();
    for (idx, cell) in history.iter().enumerate() {
        match cell {
            HistoryCellType::Request {
                text,
            } => {
                let id = format!("msg-{}", idx + 1);
                messages.push(StoredMessage {
                    id: id.clone(),
                    sender: MessageSender::User,
                    text: text.clone(),
                    reasoning_text: None,
                    model_id: model_repo_id.map(str::to_string),
                    model_name: model_name.map(str::to_string),
                    timestamp_ms: now,
                    versions: vec![MessageVersionRecord {
                        id,
                        text: text.clone(),
                        reasoning_text: None,
                        model_id: model_repo_id.unwrap_or_default().to_string(),
                        model_name: model_name.unwrap_or_default().to_string(),
                        timestamp_ms: now,
                        attachment_hashes: Vec::new(),
                        stats: None,
                        transcript: None,
                        parsed: None,
                        error: None,
                    }],
                    current_version_index: 0,
                    attachment_hashes: Vec::new(),
                    stats: None,
                    transcript: None,
                    parsed: None,
                    error: None,
                });
            },
            HistoryCellType::ChatTranscript {
                items,
                ..
            } => {
                let text = items
                    .iter()
                    .filter_map(|item| match item {
                        TranscriptItem::Text(value) => Some(value.as_str()),
                        _ => None,
                    })
                    .collect::<Vec<_>>()
                    .join("\n");
                let reasoning = items
                    .iter()
                    .filter_map(|item| match item {
                        TranscriptItem::Thinking(value) => Some(value.as_str()),
                        _ => None,
                    })
                    .collect::<Vec<_>>()
                    .join("\n");
                let id = format!("msg-{}", idx + 1);
                let reasoning_text = (!reasoning.is_empty()).then_some(reasoning);
                messages.push(StoredMessage {
                    id: id.clone(),
                    sender: MessageSender::Assistant,
                    text: text.clone(),
                    reasoning_text: reasoning_text.clone(),
                    model_id: model_repo_id.map(str::to_string),
                    model_name: model_name.map(str::to_string),
                    timestamp_ms: now,
                    versions: vec![MessageVersionRecord {
                        id,
                        text,
                        reasoning_text,
                        model_id: model_repo_id.unwrap_or_default().to_string(),
                        model_name: model_name.unwrap_or_default().to_string(),
                        timestamp_ms: now,
                        attachment_hashes: Vec::new(),
                        stats: None,
                        transcript: None,
                        parsed: None,
                        error: None,
                    }],
                    current_version_index: 0,
                    attachment_hashes: Vec::new(),
                    stats: None,
                    transcript: None,
                    parsed: None,
                    error: None,
                });
            },
            _ => {},
        }
    }
    let record = ConversationRecord {
        version: 1,
        id: "cli-session".to_string(),
        title: title.unwrap_or("Uzu CLI Chat").to_string(),
        model_repo_id: model_repo_id.map(str::to_string),
        model_name: model_name.map(str::to_string),
        created_at_ms: now,
        updated_at_ms: now,
        messages,
    };
    serialize_to_markdown(&record)
}

pub fn write_save_target(
    path: &Path,
    content: &str,
    force_overwrite: bool,
) -> Result<()> {
    if path.exists() && !force_overwrite {
        bail!("File already exists (use /save! to overwrite): {}", path.display());
    }
    if let Some(parent) = path.parent().filter(|parent| !parent.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }
    fs::write(path, content)?;
    Ok(())
}

pub fn copy_to_clipboard(text: &str) -> Result<()> {
    #[cfg(target_os = "macos")]
    let candidates: &[(&str, &[&str])] = &[("pbcopy", &[])];
    #[cfg(target_os = "windows")]
    let candidates: &[(&str, &[&str])] = &[("clip.exe", &[])];
    #[cfg(all(unix, not(target_os = "macos")))]
    let candidates: &[(&str, &[&str])] =
        &[("wl-copy", &[]), ("xclip", &["-selection", "clipboard"]), ("xsel", &["--clipboard", "--input"])];

    for (program, args) in candidates {
        let Ok(mut child) = Command::new(program).args(*args).stdin(Stdio::piped()).spawn() else {
            continue;
        };
        if let Some(mut stdin) = child.stdin.take() {
            stdin.write_all(text.as_bytes())?;
        }
        let status = child.wait()?;
        if status.success() {
            return Ok(());
        }
    }
    bail!("No working system clipboard utility found")
}
