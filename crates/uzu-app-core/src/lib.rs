pub mod app_core;
pub mod cat;
pub mod catalog;
pub mod chart;
pub mod chat_runner;
pub mod cleanup;
pub mod cli_installer;
pub mod conversation_store;
pub mod error;
pub mod events;
pub mod family_view;
pub mod icons;
pub mod logging;
pub mod markdown;
pub mod math;
pub mod paths;
pub mod reasoning;
pub mod residency;
pub mod sampling;
pub mod settings;
pub mod stream_coalescer;
pub mod task_runners;
pub mod telemetry;
pub mod theme;
pub mod tools;
pub mod transcript;
pub mod view_models;

pub use app_core::{AppCore, AppCoreConfig};
pub use cat::{
    BirdGamePhase, BirdGameState, BirdPipe, CatAnimator, CatDetail, CatDrawOp, CatFace, CatLocalTransform, CatLook,
    CatPaintTone, CatPathCmd, CatPetPhysics, CatPoseId, CatRenderFrame, CatSettings, CatStateId, CatZParticle,
    ChatGreeting, FIRST_GREETING, FloatingHeart, GREETINGS, PetTransform, build_render_frame, choose_greeting,
};
pub use catalog::{CatalogManager, CatalogModelEntry, CatalogSnapshotView, DownloadCommand, primary_repo_id};
pub use chart::{
    ChartDataset, ChartDatum, ChartHeight, ChartPoint, ChartSpec, ChartTable, ChartType, ChartValidationError,
    NormalizedChartGeometry, NormalizedChartPoint, NormalizedChartSeries, NormalizedPieSlice, chart_table,
    chart_to_markdown, normalize_chart_geometry,
};
pub use chat_runner::{
    DirectRunRequest, RegenerateRequest, RunCompletion, SendMessageRequest, TITLE_GEN_RUN_ID, generate_title,
    regenerate_chat_turn, run_chat_turn, run_direct_stream,
};
pub use cleanup::{CategoryUsage, CleanupCategory, CleanupPreview, CleanupResult};
pub use cli_installer::{CliInstallOutcome, CliInstallStatus, WRAPPER_MARKER, WRAPPER_PATH};
pub use conversation_store::{
    ConversationRecord, ConversationStore, ConversationSummary, MAX_FILES_PER_MESSAGE, MAX_SINGLE_FILE_BYTES,
    MAX_TOTAL_ATTACHMENTS_BYTES, MessageSender, MessageVersionRecord, SUPPORTED_TEXT_EXTENSIONS, StoredMessage,
    UNTITLED_CHAT_TITLE, default_zip_export_filename, serialize_to_markdown,
};
pub use error::{AppCoreError, AppCoreResult};
pub use events::{
    AppEvent, AppEventEnvelope, DownloadEventSnapshot, DownloadPhaseKind, EventBus, ParsedTextSnapshot,
    RuntimeSessionSnapshot,
};
pub use family_view::{
    ModelFamilyGroup, SplitModelName, extract_family, family_key_for_model, format_bytes, format_model_size,
    format_repo_short_name, split_model_name,
};
pub use icons::{IconId, IconVectorSpec, VectorPath, icon_spec};
pub use logging::AppLogger;
pub use markdown::{InlineSpan, ListItem, MarkdownBlock, MarkdownDocument, parse_markdown};
pub use math::{MathExpression, MathNode, parse_math};
pub use paths::{
    APP_BUNDLE_IDENTIFIER, APP_DISPLAY_NAME, AppPathOverrides, AppPaths, STORAGE_FOLDER_NAME, write_atomic,
};
pub use reasoning::{
    ReasoningOption, ReasoningSupport, ThinkingPreference, effort_label, is_reasoning_adjustable,
    model_reasoning_support, model_supports_tools, model_supports_vision, parse_reasoning_effort, reasoning_options,
    resolve_requested_effort,
};
pub use residency::{ResidencyManager, ResidentSession, SessionToolsOptions};
pub use sampling::{
    DEFAULT_SUFFIX_REPETITION_LENGTH, ModelParams, SamplingDefaultsView, SamplingMode, SamplingPolicyPayload,
    SamplingPreferences, TEMPERATURE_MIN, TOP_P_MIN, sampling_parameters_summary,
};
pub use settings::{
    AppSettings, DEFAULT_AUTO_EJECT_MINUTES, MAX_AUTO_EJECT_MINUTES, MIN_AUTO_EJECT_MINUTES, SettingsStore,
    ZOOM_LEVELS, ZoomStep, next_zoom_level,
};
pub use shoji::types::{
    basic::ReasoningEffort,
    session::chat::{ChatReplyFinishReason, ChatRole},
};
pub use stream_coalescer::StreamCoalescer;
pub use task_runners::{
    ClassificationInputMessage, ClassificationOutput, ClassificationOutputProbabilities, ClassificationRole,
    ClassificationStats, DecisionAnswer, DecisionInput, DecisionOption, DecisionOutput, DecisionQuestion,
    DecisionResult, DecisionStats, run_classification, run_decision,
};
pub use telemetry::{TelemetryClient, TelemetryEvent, analytics_enabled_from_json};
pub use theme::{
    CHAT_WIDTH_MEDIUM, CHAT_WIDTH_NARROW, CHAT_WIDTH_WIDE, MOBILE_BREAKPOINT_PX, RgbaColor, SIDEBAR_DEFAULT_WIDTH_PX,
    SIDEBAR_MAX_WIDTH_PX, SIDEBAR_MIN_WIDTH_PX, ThemeMode, ThemePalette, WINDOW_MIN_HEIGHT_PX, WINDOW_MIN_WIDTH_PX,
};
pub use tools::{ChatNaming, TITLE_SOFT_LIMIT, TITLE_TARGET_LENGTH, builtin_tool_descriptors, resolve_tool_enabled};
pub use transcript::{
    ChatInputMessage, ReplyTextAccumulator, RunStatsSection, SessionOutputStats, TotalStats, TranscriptBuilder,
    TranscriptItem, TranscriptUpdate,
};
pub use uzu::engine::ModelScope;
pub use view_models::{
    AppRoute, CatalogModelRowViewModel, CatalogViewModel, ChatThreadViewModel, ComposerViewModel, FooterViewModel,
    MessageRowViewModel, SettingsViewModel, SidebarViewModel, WelcomeViewModel, build_footer_view_model,
};
