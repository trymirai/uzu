use std::path::PathBuf;

use uzu_app_core::{
    AppCore, AppCoreConfig, AppPathOverrides, AppPaths, BirdGamePhase, BirdGameState, CatAnimator, CatPetPhysics,
    CatSettings, CatStateId, ChartDataset, ChartDatum, ChartSpec, ChartType, ConversationStore, EventBus,
    MarkdownBlock, SettingsStore, ZoomStep, parse_markdown, parse_math,
};

#[test]
fn paths_and_legacy_migration_preserve_user_chats() {
    let dir = tempfile::tempdir().unwrap();
    let cache_dir = dir.path().join("cache");
    let data_dir = dir.path().join("data");
    let paths = AppPaths::from_roots(cache_dir.clone(), data_dir.clone(), None);
    assert_eq!(paths.pipeline_cache_dir, cache_dir.join("pipelines"));
    assert_eq!(paths.legacy_chats_dir, data_dir.join("chats"));
    paths.ensure_directories().unwrap();

    std::fs::create_dir_all(&paths.legacy_chats_dir).unwrap();
    std::fs::write(paths.legacy_global_instructions_path(), "Be concise.").unwrap();
    std::fs::write(
        paths.legacy_chats_dir.join("chat-alpha.md"),
        "# Alpha Chat\n\n**Model:** Qwen3-4B\n\n---\n\n## 👤 You - 2026-01-01T00:00:00Z\n<!-- START_CONTENT -->\nHi there\n<!-- END_CONTENT -->\n\n## 🤖 Assistant (Qwen3-4B) - 2026-01-01T00:00:01Z\n<!-- START_CONTENT -->\nHello!\n<!-- END_CONTENT -->\n",
    )
    .unwrap();

    let logger = uzu_app_core::AppLogger::from_paths(&paths);
    let settings = SettingsStore::new(paths.settings_path.clone(), logger);
    let conversations = ConversationStore::from_paths(&paths);
    let bus = EventBus::new();

    let count = conversations.migrate_legacy_if_needed(&settings).unwrap();
    assert_eq!(count, 1);
    assert_eq!(settings.load().unwrap().global_instructions, "Be concise.");

    let loaded = conversations.get("chat-alpha").unwrap().expect("migrated conversation");
    assert_eq!(loaded.title, "Alpha Chat");
    assert_eq!(loaded.messages.len(), 2);

    // Attachment hashing, markdown export, and zip archive creation.
    let hash = conversations.store_attachment(b"hello attachment").unwrap();
    assert_eq!(conversations.load_attachment(&hash).unwrap(), b"hello attachment");
    assert!(conversations.export_markdown("chat-alpha").unwrap().unwrap().contains("# Alpha Chat"));
    let zip_bytes = conversations.export_all_zip().unwrap().unwrap();
    assert!(zip_bytes.starts_with(b"PK"));

    // Idempotent second run does not re-import.
    assert_eq!(conversations.migrate_legacy_if_needed(&settings).unwrap(), 0);

    // Zoom & unknown settings keys round-trip.
    let patched = settings
        .patch_json(
            &bus,
            serde_json::json!({ "customFlag": "keep", "autoEjectMinutes": 1000.0 }).as_object().unwrap().clone(),
        )
        .unwrap();
    assert_eq!(patched.clamped_auto_eject_ms(), (true, 240 * 60_000));
    let next_zoom = settings.step_zoom(&bus, ZoomStep::In).unwrap();
    assert!(next_zoom > 1.0);
    assert_eq!(settings.load_raw().unwrap().get("customFlag").and_then(|v| v.as_str()), Some("keep"));
}

#[test]
fn cat_animator_pet_physics_and_bird_game_step_cleanly() {
    let mut anim = CatAnimator::new(CatSettings::default().for_size(160.0));
    anim.set_state(CatStateId::Thinking);
    anim.set_pointer(0.5, -0.25);
    let _ = anim.step(0.016);
    let frame = anim.render_frame(160.0);
    assert_eq!(frame.view_box_size, 160.0);
    assert!(!frame.ops.is_empty());
    assert_eq!(anim.pack_face().len(), 28);

    let mut pet = CatPetPhysics::default();
    pet.trigger_pet(0.5);
    let tr = pet.step(0.016);
    assert!(tr.active);
    assert!(!tr.hearts.is_empty());

    let mut bird = BirdGameState::new(3);
    assert_eq!(bird.phase, BirdGamePhase::Playing);
    bird.flap();
    let _ = bird.step(0.016);
    bird.reset();
    assert_eq!(bird.score, 0);
}

#[test]
fn markdown_math_and_chart_validation_match_contract() {
    let doc = parse_markdown("# Heading\n\n$$\n\\frac{a}{b}\n$$\n\n```rust\nfn main() {}\n```");
    assert!(matches!(
        doc.blocks.first(),
        Some(MarkdownBlock::Heading {
            level: 1,
            ..
        })
    ));
    assert!(doc.blocks.iter().any(|b| matches!(
        b,
        MarkdownBlock::MathBlock {
            closed: true,
            ..
        }
    )));
    assert!(doc.blocks.iter().any(|b| matches!(b, MarkdownBlock::CodeBlock { language: Some(l), .. } if l == "rust")));

    let math = parse_math("\\sqrt{x^2}", false);
    assert!(!math.readable_text.is_empty());

    let chart = ChartSpec {
        kind: ChartType::Bar,
        title: "Latency".to_string(),
        height: None,
        labels: Some(vec!["Q1".to_string(), "Q2".to_string()]),
        datasets: vec![ChartDataset {
            label: "CPU".to_string(),
            data: vec![ChartDatum::Number(12.0), ChartDatum::Number(18.0)],
        }],
        x_label: None,
        y_label: None,
    };
    chart.validate().unwrap();
}

#[tokio::test]
async fn local_app_core_starts_without_network_or_corrupt_settings() {
    let dir = tempfile::tempdir().unwrap();
    let cache_dir = dir.path().join("cache");
    let data_dir = dir.path().join("data");
    std::fs::create_dir_all(&data_dir).unwrap();
    std::fs::write(data_dir.join("settings.json"), "{ invalid json").unwrap();

    let core = AppCore::new(AppCoreConfig {
        path_overrides: AppPathOverrides {
            cache_dir: Some(PathBuf::from(&cache_dir)),
            data_dir: Some(PathBuf::from(&data_dir)),
            local_model_dir: None,
        },
        local_only: true,
        import_env: false,
        use_mirai_registry: false,
        bundled_cli_available: false,
        extra_registries: Vec::new(),
    })
    .await
    .unwrap();

    assert!(
        core.load_settings().is_err()
            || core.paths().settings_path.exists()
            || data_dir.join("settings.corrupt.json").exists()
    );
    assert!(core.list_conversations().unwrap().is_empty());
}
