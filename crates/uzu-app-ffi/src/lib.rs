pub mod cat_controller;
pub mod ffi_core;
pub mod runtime;

pub use cat_controller::{
    BirdController, CatController, FfiBirdGamePhase, FfiBirdPipe, FfiBirdSnapshot, FfiCatDrawOp, FfiCatLocalTransform,
    FfiCatPaintTone, FfiCatPathCmd, FfiCatRect, FfiCatRenderFrame, FfiCatState, FfiCatZParticle, FfiChatGreeting,
    FfiFloatingHeart,
};
pub use ffi_core::{
    FfiAppCore, FfiAppEvent, FfiAppEventEnvelope, FfiCatalogModelRowViewModel, FfiCatalogViewModel, FfiCategoryUsage,
    FfiChartDataset, FfiChartDatum, FfiChartHeight, FfiChartPoint, FfiChartSpec, FfiChartType, FfiChatThreadViewModel,
    FfiCleanupCategory, FfiCleanupPreview, FfiCleanupResult, FfiCliInstallOutcome, FfiCliInstallStatus,
    FfiConversationSummary, FfiDownloadCommand, FfiDownloadEventSnapshot, FfiDownloadPhase, FfiError, FfiEventStream,
    FfiFooterViewModel, FfiIconId, FfiIconVectorSpec, FfiMathExpression, FfiMessageRowViewModel, FfiMessageSender,
    FfiModelFamilyGroup, FfiModelParams, FfiModelScope, FfiParsedTextSnapshot, FfiReasoningEffort, FfiReasoningSupport,
    FfiRegenerateRequest, FfiRgbaColor, FfiRunCompletion, FfiRunStatsSection, FfiRuntimeSessionSnapshot,
    FfiSamplingPolicy, FfiSendMessageRequest, FfiSessionOutputStats, FfiSettingsViewModel, FfiThemeMode,
    FfiThemePalette, FfiTotalStats, FfiTranscriptItem, FfiVectorPath, FfiZoomStep, ffi_icon_vector_spec,
    ffi_parse_markdown_json, ffi_theme_palette,
};

uniffi::setup_scaffolding!();
