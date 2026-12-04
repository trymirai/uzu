use std::sync::Arc;

use shoji::{
    traits::Registry,
    types::{basic::SamplingParameters, model::Model},
};
use tokio::sync::broadcast;
use uzu::{
    engine::{Engine, EngineConfig, ModelScope},
    registry::RegistryError,
};

use crate::{
    cat::{CatStateId, ChatGreeting, choose_greeting},
    catalog::{CatalogManager, DownloadCommand},
    chat_runner::{
        DirectRunRequest, RegenerateRequest, RunCompletion, SendMessageRequest, regenerate_chat_turn, run_chat_turn,
        run_direct_stream,
    },
    cleanup::{CleanupCategory, CleanupPreview, CleanupResult, cleanup_execute, cleanup_preview},
    cli_installer::{CliInstallOutcome, CliInstallStatus, cli_status, install_cli},
    conversation_store::{ConversationRecord, ConversationStore, ConversationSummary},
    error::{AppCoreError, AppCoreResult},
    events::{AppEventEnvelope, EventBus, RuntimeSessionSnapshot},
    logging::{AppLogger, EngineLogGuard, start_engine_log},
    paths::{AppPathOverrides, AppPaths},
    residency::ResidencyManager,
    sampling::ModelParams,
    settings::{AppSettings, SettingsStore, ZoomStep},
    task_runners::{
        ClassificationMessage, ClassificationOutput, DecisionInput, DecisionOutput, run_classification, run_decision,
    },
    telemetry::TelemetryClient,
    view_models::{CatalogViewModel, ChatThreadViewModel, FooterViewModel, SettingsViewModel, build_footer_view_model},
};

pub struct AppCoreConfig {
    pub path_overrides: AppPathOverrides,
    pub local_only: bool,
    pub import_env: bool,
    pub use_mirai_registry: bool,
    pub bundled_cli_available: bool,
    pub extra_registries: Vec<Box<dyn Registry<Error = RegistryError>>>,
}

impl Default for AppCoreConfig {
    fn default() -> Self {
        Self {
            path_overrides: AppPathOverrides::default(),
            local_only: false,
            import_env: true,
            use_mirai_registry: true,
            bundled_cli_available: false,
            extra_registries: Vec::new(),
        }
    }
}

pub struct AppCore {
    paths: AppPaths,
    _engine_log: EngineLogGuard,
    logger: AppLogger,
    events: Arc<EventBus>,
    settings: Arc<SettingsStore>,
    conversations: Arc<ConversationStore>,
    telemetry: Arc<TelemetryClient>,
    catalog: Arc<CatalogManager>,
    residency: Arc<ResidencyManager>,
    engine: Engine,
    bundled_cli_available: bool,
}

impl AppCore {
    pub async fn new(config: AppCoreConfig) -> AppCoreResult<Arc<Self>> {
        let paths = AppPaths::resolve(config.path_overrides)?;
        paths.ensure_directories()?;

        let engine_log = start_engine_log(&paths.cache_dir);
        let logger = AppLogger::from_paths(&paths);
        let events = Arc::new(EventBus::new());
        let settings = Arc::new(SettingsStore::new(paths.settings_path.clone(), logger.clone()));
        let conversations = Arc::new(ConversationStore::from_paths(&paths));
        conversations.migrate_legacy_if_needed(&settings)?;

        let initial_settings = match settings.load() {
            Ok(loaded) => loaded,
            Err(AppCoreError::CorruptSettings {
                backup_path,
                source,
            }) => {
                logger.warn(
                    "settings:recovered-default",
                    Some(serde_json::json!({
                        "backupPath": backup_path.display().to_string(),
                        "error": source.to_string(),
                    })),
                );
                AppSettings::default()
            },
            Err(err) => return Err(err),
        };

        let mut engine_config = if config.import_env {
            EngineConfig::from_env()
        } else {
            EngineConfig::default()
        }
        .with_base_path(Some(paths.cache_dir.to_string_lossy().into_owned()))
        .with_use_mirai_registry(config.use_mirai_registry);
        if let Some(local_dir) = &paths.local_model_dir {
            engine_config = engine_config.with_local_path(local_dir.to_string_lossy().into_owned());
        }

        let pipeline_cache_dir = Some(paths.pipeline_cache_dir.clone());
        let engine = if config.local_only {
            Engine::local_only_with_pipeline_cache(engine_config, pipeline_cache_dir).await?
        } else {
            Engine::new_with_pipeline_cache(engine_config, pipeline_cache_dir).await?
        };
        for registry in config.extra_registries {
            engine.add_registry(registry).await?;
        }

        let telemetry = Arc::new(TelemetryClient::default());
        telemetry.apply_enabled(initial_settings.analytics_enabled);

        let residency = Arc::new(ResidencyManager::default());
        let (auto_eject_enabled, auto_eject_ms) = initial_settings.clamped_auto_eject_ms();
        residency.apply_auto_eject_config(auto_eject_enabled, auto_eject_ms, Arc::clone(&events));

        let catalog = Arc::new(CatalogManager::new(paths.readiness_path.clone()));
        catalog.ensure_watcher(engine.clone(), Arc::clone(&events), Arc::clone(&telemetry), logger.clone());
        if !config.local_only {
            catalog.spawn_auto_resume(engine.clone(), logger.clone());
        }

        Ok(Arc::new(Self {
            paths,
            _engine_log: engine_log,
            logger,
            events,
            settings,
            conversations,
            telemetry,
            catalog,
            residency,
            engine,
            bundled_cli_available: config.bundled_cli_available,
        }))
    }

    pub fn paths(&self) -> &AppPaths {
        &self.paths
    }

    pub fn engine(&self) -> &Engine {
        &self.engine
    }

    pub fn events(&self) -> &Arc<EventBus> {
        &self.events
    }

    pub fn subscribe_events(&self) -> broadcast::Receiver<AppEventEnvelope> {
        self.events.subscribe()
    }

    pub fn logger(&self) -> &AppLogger {
        &self.logger
    }

    pub fn settings_store(&self) -> &Arc<SettingsStore> {
        &self.settings
    }

    pub fn conversation_store(&self) -> &Arc<ConversationStore> {
        &self.conversations
    }

    pub fn catalog_manager(&self) -> &Arc<CatalogManager> {
        &self.catalog
    }

    pub fn residency_manager(&self) -> &Arc<ResidencyManager> {
        &self.residency
    }

    pub async fn catalog_view(
        &self,
        scope: ModelScope,
    ) -> AppCoreResult<CatalogViewModel> {
        let snapshot = self.catalog.snapshot(&self.engine, scope).await?;
        Ok(CatalogViewModel::from(snapshot))
    }

    pub async fn refresh_catalog(&self) -> AppCoreResult<()> {
        self.engine.refresh_catalog().await?;
        Ok(())
    }

    pub async fn resolve_model(
        &self,
        reference: &str,
    ) -> AppCoreResult<Model> {
        self.catalog.find_model_by_reference(&self.engine, reference).await
    }

    pub async fn download_command(
        &self,
        reference: &str,
        command: DownloadCommand,
    ) -> AppCoreResult<()> {
        self.catalog.run_download_command(&self.engine, reference, command, &self.logger).await
    }

    pub async fn suspend_downloads_for_os(&self) -> AppCoreResult<Vec<String>> {
        Ok(self.engine.suspend_all_downloads_for_os().await?)
    }

    pub async fn resume_os_suspended_downloads(&self) -> AppCoreResult<()> {
        Ok(self.engine.resume_os_suspended_downloads().await?)
    }

    pub async fn runtime_snapshot(&self) -> Option<RuntimeSessionSnapshot> {
        self.residency.active_snapshot().await
    }

    pub async fn footer_view_model(
        &self,
        is_apple_host: bool,
    ) -> AppCoreResult<FooterViewModel> {
        let runtime = self.residency.active_snapshot().await;
        let catalog = self.catalog.snapshot(&self.engine, ModelScope::Chat).await?;
        let busy = self.residency.run_lock.try_lock().is_err();
        Ok(build_footer_view_model(runtime.as_ref(), &catalog.models, busy, is_apple_host))
    }

    pub async fn eject_model(&self) -> bool {
        self.residency.evict_any(&self.events).await
    }

    pub async fn active_sampling_defaults(&self) -> Option<SamplingParameters> {
        self.residency.active_sampling_defaults().await
    }

    pub fn list_conversations(&self) -> AppCoreResult<Vec<ConversationSummary>> {
        self.conversations.list()
    }

    pub fn create_conversation(
        &self,
        id: Option<String>,
        title: Option<String>,
        model_repo_id: Option<String>,
        model_name: Option<String>,
    ) -> AppCoreResult<ConversationRecord> {
        self.conversations.create(&self.events, id, title, model_repo_id, model_name)
    }

    pub fn get_conversation(
        &self,
        id: &str,
    ) -> AppCoreResult<Option<ConversationRecord>> {
        self.conversations.get(id)
    }

    pub fn chat_thread_view(
        &self,
        id: &str,
        is_generating: bool,
        cat_state: CatStateId,
    ) -> AppCoreResult<Option<ChatThreadViewModel>> {
        Ok(self
            .conversations
            .get(id)?
            .map(|record| ChatThreadViewModel::from_record(&record, is_generating, cat_state)))
    }

    pub fn rename_conversation(
        &self,
        id: &str,
        title: String,
    ) -> AppCoreResult<ConversationRecord> {
        self.conversations.rename(&self.events, id, title)
    }

    pub fn select_message_version(
        &self,
        chat_id: &str,
        message_id: &str,
        version_index: usize,
    ) -> AppCoreResult<ConversationRecord> {
        self.conversations.select_version(&self.events, chat_id, message_id, version_index)
    }

    pub fn delete_conversation(
        &self,
        id: &str,
    ) -> AppCoreResult<()> {
        self.conversations.delete(&self.events, id)
    }

    pub fn clear_conversations(&self) -> AppCoreResult<()> {
        self.conversations.clear_all(&self.events)
    }

    pub fn store_attachment(
        &self,
        bytes: &[u8],
    ) -> AppCoreResult<String> {
        self.conversations.store_attachment(bytes)
    }

    pub fn load_attachment(
        &self,
        hash: &str,
    ) -> AppCoreResult<Vec<u8>> {
        self.conversations.load_attachment(hash)
    }

    pub fn export_chat_markdown(
        &self,
        id: &str,
    ) -> AppCoreResult<Option<String>> {
        self.conversations.export_markdown(id)
    }

    pub fn export_all_chats_zip(&self) -> AppCoreResult<Option<Vec<u8>>> {
        self.conversations.export_all_zip()
    }

    pub async fn send_message(
        &self,
        request: SendMessageRequest,
    ) -> AppCoreResult<RunCompletion> {
        run_chat_turn(
            &self.engine,
            &self.catalog,
            &self.residency,
            &self.conversations,
            &self.settings,
            &self.events,
            &self.telemetry,
            &self.logger,
            request,
        )
        .await
    }

    pub async fn regenerate_message(
        &self,
        request: RegenerateRequest,
    ) -> AppCoreResult<RunCompletion> {
        regenerate_chat_turn(
            &self.engine,
            &self.catalog,
            &self.residency,
            &self.conversations,
            &self.settings,
            &self.events,
            &self.telemetry,
            &self.logger,
            request,
        )
        .await
    }

    pub async fn run_direct_stream(
        &self,
        request: DirectRunRequest,
    ) -> AppCoreResult<RunCompletion> {
        run_direct_stream(
            &self.engine,
            &self.catalog,
            &self.residency,
            &self.settings,
            &self.events,
            &self.telemetry,
            &self.logger,
            request,
        )
        .await
    }

    pub fn cancel_run(
        &self,
        run_id: &str,
    ) {
        self.residency.request_cancel(run_id);
    }

    pub async fn classify(
        &self,
        model_ref: &str,
        messages: Vec<ClassificationMessage>,
    ) -> AppCoreResult<ClassificationOutput> {
        run_classification(&self.engine, &self.catalog, &self.residency, &self.events, model_ref, messages).await
    }

    pub async fn decide(
        &self,
        model_ref: &str,
        input: DecisionInput,
    ) -> AppCoreResult<DecisionOutput> {
        run_decision(&self.engine, &self.catalog, &self.residency, &self.events, model_ref, input).await
    }

    pub fn load_settings(&self) -> AppCoreResult<AppSettings> {
        self.settings.load()
    }

    pub fn settings_view_model(
        &self,
        system_dark: bool,
    ) -> AppCoreResult<SettingsViewModel> {
        let settings = self.settings.load()?;
        Ok(SettingsViewModel::from_settings(&settings, system_dark))
    }

    pub fn patch_settings_json(
        &self,
        patch: serde_json::Map<String, serde_json::Value>,
    ) -> AppCoreResult<AppSettings> {
        let updated = self.settings.patch_json(&self.events, patch)?;
        self.apply_runtime_settings(&updated);
        Ok(updated)
    }

    pub fn update_settings(
        &self,
        mutate: impl FnOnce(&mut AppSettings) -> AppCoreResult<()>,
    ) -> AppCoreResult<AppSettings> {
        let updated = self.settings.update(&self.events, mutate)?;
        self.apply_runtime_settings(&updated);
        Ok(updated)
    }

    pub fn set_model_params(
        &self,
        repo_id: &str,
        params: Option<ModelParams>,
    ) -> AppCoreResult<AppSettings> {
        self.settings.set_model_params(&self.events, repo_id, params)
    }

    pub fn step_zoom(
        &self,
        step: ZoomStep,
    ) -> AppCoreResult<f64> {
        self.settings.step_zoom(&self.events, step)
    }

    pub fn record_bird_score(
        &self,
        score: u32,
    ) -> AppCoreResult<u32> {
        let updated = self.settings.update(&self.events, |settings| {
            if score > settings.bird_best_score {
                settings.bird_best_score = score;
            }
            Ok(())
        })?;
        Ok(updated.bird_best_score)
    }

    pub fn next_greeting(
        &self,
        seed: u64,
    ) -> AppCoreResult<ChatGreeting> {
        let current = self.settings.load()?;
        let chosen = choose_greeting(current.greeting_seen, current.greeting_last_index, seed);
        self.settings.update(&self.events, |settings| {
            settings.greeting_seen = true;
            settings.greeting_last_index = chosen.index;
            Ok(())
        })?;
        Ok(chosen)
    }

    pub fn cli_status(&self) -> CliInstallStatus {
        cli_status(self.bundled_cli_available)
    }

    pub fn install_cli(&self) -> AppCoreResult<CliInstallOutcome> {
        install_cli(self.bundled_cli_available)
    }

    pub async fn cleanup_preview(
        &self,
        extra_skip_ids: &[String],
    ) -> CleanupPreview {
        cleanup_preview(&self.engine, &self.catalog, &self.conversations, &self.logger, &self.residency, extra_skip_ids)
            .await
    }

    pub async fn cleanup_execute(
        &self,
        categories: &[CleanupCategory],
        extra_skip_ids: &[String],
    ) -> AppCoreResult<CleanupResult> {
        cleanup_execute(
            &self.engine,
            &self.catalog,
            &self.conversations,
            &self.logger,
            &self.residency,
            &self.events,
            categories,
            extra_skip_ids,
        )
        .await
    }

    pub fn read_logs(&self) -> AppCoreResult<String> {
        self.logger.read_combined_logs()
    }

    pub fn clear_logs(&self) -> AppCoreResult<()> {
        self.logger.clear_logs()
    }

    fn apply_runtime_settings(
        &self,
        settings: &AppSettings,
    ) {
        self.telemetry.apply_enabled(settings.analytics_enabled);
        let (enabled, idle_ms) = settings.clamped_auto_eject_ms();
        self.residency.apply_auto_eject_config(enabled, idle_ms, Arc::clone(&self.events));
    }
}
