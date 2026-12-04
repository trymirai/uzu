use tempfile::tempdir;
use uzu::storage::{DownloadPhase, DownloadState};

use super::*;
use crate::{
    common::cli_helpers::{extract_code_blocks, write_save_target},
    interactive::{
        components::{HistoryCellType, TranscriptItem, filter_commands},
        flows::{FlowRegistry, HelpFlow, SettingsFlow},
    },
};

#[test]
fn storage_columns_classify_and_format_states() {
    let local = DownloadState {
        total_bytes: 2_000_000_000,
        downloaded_bytes: 2_000_000_000,
        phase: DownloadPhase::Downloaded {},
    };
    assert_eq!(classify_column(&local), StorageColumn::Local);
    assert!(entry_description(StorageColumn::Local, &local).contains("GB"));

    let downloading = DownloadState {
        total_bytes: 1_000_000,
        downloaded_bytes: 500_000,
        phase: DownloadPhase::Downloading {},
    };
    assert_eq!(classify_column(&downloading), StorageColumn::Downloading);
    assert!(entry_description(StorageColumn::Downloading, &downloading).starts_with("50%"));

    let available = DownloadState {
        total_bytes: 0,
        downloaded_bytes: 0,
        phase: DownloadPhase::NotDownloaded {},
    };
    assert_eq!(classify_column(&available), StorageColumn::Available);
    assert_eq!(entry_description(StorageColumn::Available, &available), "-");
}

#[test]
fn code_blocks_and_save_guard_work() {
    let history = vec![HistoryCellType::ChatTranscript {
        items: vec![TranscriptItem::Text(
            "Here is Rust:\n```rust\nfn main() {}\n```\nAnd JSON:\n```json\n{\"ok\":true}\n```".to_string(),
        )],
        stats: None,
    }];
    let blocks = extract_code_blocks(&history);
    assert_eq!(blocks.len(), 2);
    assert_eq!(blocks[0].index, 1);
    assert_eq!(blocks[0].language, "rust");
    assert_eq!(blocks[1].index, 2);
    assert_eq!(blocks[1].language, "json");

    let dir = tempdir().unwrap();
    let target = dir.path().join("out.rs");
    write_save_target(&target, "fn main() {}", false).unwrap();
    assert!(write_save_target(&target, "changed", false).is_err());
    write_save_target(&target, "changed", true).unwrap();
    assert_eq!(std::fs::read_to_string(&target).unwrap(), "changed");
}

#[test]
fn command_filtering_supports_prefix_and_arguments() {
    let registry = FlowRegistry::default().register("help", "Show commands", false, || Box::new(HelpFlow)).register(
        "settings",
        "Configure thinking and sampling",
        true,
        || Box::new(SettingsFlow),
    );
    let commands = registry.commands();

    assert_eq!(filter_commands(&commands, "/he", false).len(), 1);
    assert!(filter_commands(&commands, "/set", false).is_empty());
    assert_eq!(filter_commands(&commands, "/set", true).len(), 1);
    assert!(filter_commands(&commands, "/help arg", true).is_empty());

    assert_eq!(StorageColumn::Local.shift(1), StorageColumn::Downloading);
    assert_eq!(StorageColumn::Local.shift(-1), StorageColumn::Available);
}
