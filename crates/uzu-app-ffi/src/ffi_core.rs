use std::{path::PathBuf, sync::Arc};

use tokio::sync::{Mutex as AsyncMutex, broadcast::error::RecvError};
use uzu_app_core::{
    AppCore, AppCoreConfig, AppCoreError, AppEvent, AppEventEnvelope, AppPathOverrides, CatalogModelRowViewModel,
    CatalogViewModel, CategoryUsage, ChartDataset, ChartDatum, ChartHeight, ChartPoint, ChartSpec, ChartType,
    ChatThreadViewModel, CleanupCategory, CleanupPreview, CleanupResult, CliInstallOutcome, CliInstallStatus,
    ConversationSummary, DownloadCommand, DownloadEventSnapshot, DownloadPhaseKind, FooterViewModel, IconId,
    IconVectorSpec, MarkdownDocument, MathExpression, MessageRowViewModel, MessageSender, ModelFamilyGroup,
    ModelParams, ModelScope, ParsedTextSnapshot, ReasoningEffort, ReasoningSupport, RegenerateRequest, RgbaColor,
    RunCompletion, RunStatsSection, RuntimeSessionSnapshot, SamplingPolicyPayload, SendMessageRequest,
    SettingsViewModel, ThemeMode, ThemePalette, TotalStats, TranscriptItem, VectorPath, ZoomStep, icon_spec,
    parse_markdown,
};

use crate::{cat_controller::FfiCatState, runtime::spawn_on_runtime};

#[derive(Debug, thiserror::Error, uniffi::Error)]
pub enum FfiError {
    #[error("{message}")]
    Core {
        message: String,
    },
    #[error("not found: {message}")]
    NotFound {
        message: String,
    },
    #[error("invalid input: {message}")]
    InvalidInput {
        message: String,
    },
}

impl From<AppCoreError> for FfiError {
    fn from(value: AppCoreError) -> Self {
        match &value {
            AppCoreError::ConversationNotFound {
                ..
            }
            | AppCoreError::ModelNotFound {
                ..
            }
            | AppCoreError::AttachmentNotFound {
                ..
            } => Self::NotFound {
                message: value.to_string(),
            },
            AppCoreError::InvalidInput {
                ..
            }
            | AppCoreError::InvalidPath {
                ..
            }
            | AppCoreError::UnsupportedModelKind {
                ..
            }
            | AppCoreError::ModelNotDownloaded {
                ..
            } => Self::InvalidInput {
                message: value.to_string(),
            },
            _ => Self::Core {
                message: value.to_string(),
            },
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, uniffi::Enum)]
pub enum FfiModelScope {
    All,
    Chat,
    Classification,
    Decision,
}

impl From<FfiModelScope> for ModelScope {
    fn from(value: FfiModelScope) -> Self {
        match value {
            FfiModelScope::All => Self::All,
            FfiModelScope::Chat => Self::Chat,
            FfiModelScope::Classification => Self::Classification,
            FfiModelScope::Decision => Self::Decision,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, uniffi::Enum)]
pub enum FfiDownloadCommand {
    Resume,
    Pause,
    Delete,
}

impl From<FfiDownloadCommand> for DownloadCommand {
    fn from(value: FfiDownloadCommand) -> Self {
        match value {
            FfiDownloadCommand::Resume => Self::Resume,
            FfiDownloadCommand::Pause => Self::Pause,
            FfiDownloadCommand::Delete => Self::Delete,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, uniffi::Enum)]
pub enum FfiDownloadPhase {
    NotDownloaded,
    Initializing,
    Downloading,
    Paused,
    Downloaded,
    Locked,
    Error,
}

impl From<DownloadPhaseKind> for FfiDownloadPhase {
    fn from(value: DownloadPhaseKind) -> Self {
        match value {
            DownloadPhaseKind::NotDownloaded => Self::NotDownloaded,
            DownloadPhaseKind::Initializing => Self::Initializing,
            DownloadPhaseKind::Downloading => Self::Downloading,
            DownloadPhaseKind::Paused => Self::Paused,
            DownloadPhaseKind::Downloaded => Self::Downloaded,
            DownloadPhaseKind::Locked => Self::Locked,
            DownloadPhaseKind::Error => Self::Error,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, uniffi::Enum)]
pub enum FfiReasoningEffort {
    Disabled,
    Default,
    Low,
    Medium,
    High,
    XHigh,
}

impl From<FfiReasoningEffort> for ReasoningEffort {
    fn from(value: FfiReasoningEffort) -> Self {
        match value {
            FfiReasoningEffort::Disabled => Self::Disabled,
            FfiReasoningEffort::Default => Self::Default,
            FfiReasoningEffort::Low => Self::Low,
            FfiReasoningEffort::Medium => Self::Medium,
            FfiReasoningEffort::High => Self::High,
            FfiReasoningEffort::XHigh => Self::XHigh,
        }
    }
}

impl From<ReasoningEffort> for FfiReasoningEffort {
    fn from(value: ReasoningEffort) -> Self {
        match value {
            ReasoningEffort::Disabled => Self::Disabled,
            ReasoningEffort::Default => Self::Default,
            ReasoningEffort::Low => Self::Low,
            ReasoningEffort::Medium => Self::Medium,
            ReasoningEffort::High => Self::High,
            ReasoningEffort::XHigh => Self::XHigh,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, uniffi::Enum)]
pub enum FfiReasoningSupport {
    Unsupported,
    AlwaysOn,
    Toggle {
        default_effort: FfiReasoningEffort,
    },
    Levels {
        efforts: Vec<FfiReasoningEffort>,
        default_effort: Option<FfiReasoningEffort>,
    },
}

impl From<ReasoningSupport> for FfiReasoningSupport {
    fn from(value: ReasoningSupport) -> Self {
        match value {
            ReasoningSupport::Unsupported => Self::Unsupported,
            ReasoningSupport::AlwaysOn => Self::AlwaysOn,
            ReasoningSupport::Toggle {
                default_effort,
            } => Self::Toggle {
                default_effort: default_effort.into(),
            },
            ReasoningSupport::Levels {
                efforts,
                default_effort,
            } => Self::Levels {
                efforts: efforts.into_iter().map(Into::into).collect(),
                default_effort: default_effort.map(Into::into),
            },
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, uniffi::Enum)]
pub enum FfiThemeMode {
    System,
    Dark,
    Light,
}

impl From<ThemeMode> for FfiThemeMode {
    fn from(value: ThemeMode) -> Self {
        match value {
            ThemeMode::System => Self::System,
            ThemeMode::Dark => Self::Dark,
            ThemeMode::Light => Self::Light,
        }
    }
}

impl From<FfiThemeMode> for ThemeMode {
    fn from(value: FfiThemeMode) -> Self {
        match value {
            FfiThemeMode::System => Self::System,
            FfiThemeMode::Dark => Self::Dark,
            FfiThemeMode::Light => Self::Light,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, uniffi::Record)]
pub struct FfiRgbaColor {
    pub r: u8,
    pub g: u8,
    pub b: u8,
    pub a: u8,
}

impl From<RgbaColor> for FfiRgbaColor {
    fn from(value: RgbaColor) -> Self {
        Self {
            r: value.r,
            g: value.g,
            b: value.b,
            a: value.a,
        }
    }
}

#[derive(Debug, Clone, PartialEq, uniffi::Record)]
pub struct FfiThemePalette {
    pub is_dark: bool,
    pub background: FfiRgbaColor,
    pub sidebar_background: FfiRgbaColor,
    pub sidebar_item_selected: FfiRgbaColor,
    pub sidebar_item_hover: FfiRgbaColor,
    pub surface_secondary: FfiRgbaColor,
    pub surface_tertiary: FfiRgbaColor,
    pub surface_elevated: FfiRgbaColor,
    pub surface_popover: FfiRgbaColor,
    pub surface_soft: FfiRgbaColor,
    pub user_bubble: FfiRgbaColor,
    pub user_bubble_text: FfiRgbaColor,
    pub primary: FfiRgbaColor,
    pub primary_hover: FfiRgbaColor,
    pub primary_contrast: FfiRgbaColor,
    pub text_primary: FfiRgbaColor,
    pub text_secondary: FfiRgbaColor,
    pub text_muted: FfiRgbaColor,
    pub text_disabled: FfiRgbaColor,
    pub label_title: FfiRgbaColor,
    pub label_muted: FfiRgbaColor,
    pub border_default: FfiRgbaColor,
    pub border_strong: FfiRgbaColor,
    pub border_outlined: FfiRgbaColor,
    pub control_fill: FfiRgbaColor,
    pub control_fill_hover: FfiRgbaColor,
    pub control_selected: FfiRgbaColor,
    pub slider_track: FfiRgbaColor,
    pub danger: FfiRgbaColor,
    pub danger_bg: FfiRgbaColor,
    pub success: FfiRgbaColor,
    pub success_strong: FfiRgbaColor,
    pub success_bg: FfiRgbaColor,
    pub blue: FfiRgbaColor,
    pub amber: FfiRgbaColor,
    pub progress: FfiRgbaColor,
    pub heart_pink: FfiRgbaColor,
    pub focus_ring: FfiRgbaColor,
    pub chart_series: Vec<FfiRgbaColor>,
}

impl From<ThemePalette> for FfiThemePalette {
    fn from(value: ThemePalette) -> Self {
        Self {
            is_dark: value.is_dark,
            background: value.background.into(),
            sidebar_background: value.sidebar_background.into(),
            sidebar_item_selected: value.sidebar_item_selected.into(),
            sidebar_item_hover: value.sidebar_item_hover.into(),
            surface_secondary: value.surface_secondary.into(),
            surface_tertiary: value.surface_tertiary.into(),
            surface_elevated: value.surface_elevated.into(),
            surface_popover: value.surface_popover.into(),
            surface_soft: value.surface_soft.into(),
            user_bubble: value.user_bubble.into(),
            user_bubble_text: value.user_bubble_text.into(),
            primary: value.primary.into(),
            primary_hover: value.primary_hover.into(),
            primary_contrast: value.primary_contrast.into(),
            text_primary: value.text_primary.into(),
            text_secondary: value.text_secondary.into(),
            text_muted: value.text_muted.into(),
            text_disabled: value.text_disabled.into(),
            label_title: value.label_title.into(),
            label_muted: value.label_muted.into(),
            border_default: value.border_default.into(),
            border_strong: value.border_strong.into(),
            border_outlined: value.border_outlined.into(),
            control_fill: value.control_fill.into(),
            control_fill_hover: value.control_fill_hover.into(),
            control_selected: value.control_selected.into(),
            slider_track: value.slider_track.into(),
            danger: value.danger.into(),
            danger_bg: value.danger_bg.into(),
            success: value.success.into(),
            success_strong: value.success_strong.into(),
            success_bg: value.success_bg.into(),
            blue: value.blue.into(),
            amber: value.amber.into(),
            progress: value.progress.into(),
            heart_pink: value.heart_pink.into(),
            focus_ring: value.focus_ring.into(),
            chart_series: value.chart_series.into_iter().map(Into::into).collect(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, uniffi::Enum)]
pub enum FfiZoomStep {
    In,
    Out,
    Reset,
}

impl From<FfiZoomStep> for ZoomStep {
    fn from(value: FfiZoomStep) -> Self {
        match value {
            FfiZoomStep::In => Self::In,
            FfiZoomStep::Out => Self::Out,
            FfiZoomStep::Reset => Self::Reset,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, uniffi::Enum)]
pub enum FfiCleanupCategory {
    Dialogs,
    Models,
    Logs,
}

impl From<FfiCleanupCategory> for CleanupCategory {
    fn from(value: FfiCleanupCategory) -> Self {
        match value {
            FfiCleanupCategory::Dialogs => Self::Dialogs,
            FfiCleanupCategory::Models => Self::Models,
            FfiCleanupCategory::Logs => Self::Logs,
        }
    }
}

impl From<CleanupCategory> for FfiCleanupCategory {
    fn from(value: CleanupCategory) -> Self {
        match value {
            CleanupCategory::Dialogs => Self::Dialogs,
            CleanupCategory::Models => Self::Models,
            CleanupCategory::Logs => Self::Logs,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct FfiCategoryUsage {
    pub count: u64,
    pub size_bytes: u64,
}

impl From<CategoryUsage> for FfiCategoryUsage {
    fn from(value: CategoryUsage) -> Self {
        Self {
            count: value.count,
            size_bytes: value.size_bytes,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct FfiCleanupPreview {
    pub dialogs: FfiCategoryUsage,
    pub models: FfiCategoryUsage,
    pub logs_size_bytes: u64,
}

impl From<CleanupPreview> for FfiCleanupPreview {
    fn from(value: CleanupPreview) -> Self {
        Self {
            dialogs: value.dialogs.into(),
            models: value.models.into(),
            logs_size_bytes: value.logs_size_bytes,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct FfiCleanupResult {
    pub executed: Vec<FfiCleanupCategory>,
    pub models_skipped: Vec<String>,
}

impl From<CleanupResult> for FfiCleanupResult {
    fn from(value: CleanupResult) -> Self {
        Self {
            executed: value.executed.into_iter().map(Into::into).collect(),
            models_skipped: value.models_skipped,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, uniffi::Enum)]
pub enum FfiCliInstallStatus {
    Installed,
    Foreign,
    Missing,
    Unavailable,
}

impl From<CliInstallStatus> for FfiCliInstallStatus {
    fn from(value: CliInstallStatus) -> Self {
        match value {
            CliInstallStatus::Installed => Self::Installed,
            CliInstallStatus::Foreign => Self::Foreign,
            CliInstallStatus::Missing => Self::Missing,
            CliInstallStatus::Unavailable => Self::Unavailable,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, uniffi::Enum)]
pub enum FfiCliInstallOutcome {
    Installed,
    AlreadyInstalled,
    Cancelled,
}

impl From<CliInstallOutcome> for FfiCliInstallOutcome {
    fn from(value: CliInstallOutcome) -> Self {
        match value {
            CliInstallOutcome::Installed => Self::Installed,
            CliInstallOutcome::AlreadyInstalled => Self::AlreadyInstalled,
            CliInstallOutcome::Cancelled => Self::Cancelled,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, uniffi::Enum)]
pub enum FfiIconId {
    Models,
    Chats,
    NewChat,
    Settings,
    Sidebar,
    CircleArrowDown,
    RotateCw,
    Info,
    Close,
    Ellipsis,
    CircleAlert,
    Zap,
    FileText,
    Pencil,
    Plus,
    Minus,
    Copy,
    Download,
    CircleCheck,
    Heart,
    ArrowUp,
    Eject,
    Play,
    Pause,
    StopSquare,
    Code,
}

impl From<FfiIconId> for IconId {
    fn from(value: FfiIconId) -> Self {
        match value {
            FfiIconId::Models => Self::Models,
            FfiIconId::Chats => Self::Chats,
            FfiIconId::NewChat => Self::NewChat,
            FfiIconId::Settings => Self::Settings,
            FfiIconId::Sidebar => Self::Sidebar,
            FfiIconId::CircleArrowDown => Self::CircleArrowDown,
            FfiIconId::RotateCw => Self::RotateCw,
            FfiIconId::Info => Self::Info,
            FfiIconId::Close => Self::Close,
            FfiIconId::Ellipsis => Self::Ellipsis,
            FfiIconId::CircleAlert => Self::CircleAlert,
            FfiIconId::Zap => Self::Zap,
            FfiIconId::FileText => Self::FileText,
            FfiIconId::Pencil => Self::Pencil,
            FfiIconId::Plus => Self::Plus,
            FfiIconId::Minus => Self::Minus,
            FfiIconId::Copy => Self::Copy,
            FfiIconId::Download => Self::Download,
            FfiIconId::CircleCheck => Self::CircleCheck,
            FfiIconId::Heart => Self::Heart,
            FfiIconId::ArrowUp => Self::ArrowUp,
            FfiIconId::Eject => Self::Eject,
            FfiIconId::Play => Self::Play,
            FfiIconId::Pause => Self::Pause,
            FfiIconId::StopSquare => Self::StopSquare,
            FfiIconId::Code => Self::Code,
        }
    }
}

#[derive(Debug, Clone, PartialEq, uniffi::Record)]
pub struct FfiVectorPath {
    pub d: String,
    pub filled: bool,
    pub stroked: bool,
    pub stroke_width: f32,
}

impl From<&VectorPath> for FfiVectorPath {
    fn from(value: &VectorPath) -> Self {
        Self {
            d: value.d.to_string(),
            filled: value.filled,
            stroked: value.stroked,
            stroke_width: value.stroke_width,
        }
    }
}

#[derive(Debug, Clone, PartialEq, uniffi::Record)]
pub struct FfiIconVectorSpec {
    pub view_box_size: f32,
    pub paths: Vec<FfiVectorPath>,
}

impl From<IconVectorSpec> for FfiIconVectorSpec {
    fn from(value: IconVectorSpec) -> Self {
        Self {
            view_box_size: value.view_box_size,
            paths: value.paths.iter().map(Into::into).collect(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, uniffi::Enum)]
pub enum FfiSamplingPolicy {
    Default,
    Greedy,
    Stochastic {
        temperature: Option<f64>,
        top_k: Option<i64>,
        top_p: Option<f64>,
        min_p: Option<f64>,
        repetition_penalty: Option<f64>,
        suffix_repetition_length: Option<i64>,
    },
}

impl From<FfiSamplingPolicy> for SamplingPolicyPayload {
    fn from(value: FfiSamplingPolicy) -> Self {
        match value {
            FfiSamplingPolicy::Default => Self::Default,
            FfiSamplingPolicy::Greedy => Self::Greedy,
            FfiSamplingPolicy::Stochastic {
                temperature,
                top_k,
                top_p,
                min_p,
                repetition_penalty,
                suffix_repetition_length,
            } => Self::Stochastic {
                temperature,
                top_k,
                top_p,
                min_p,
                repetition_penalty,
                suffix_repetition_length,
            },
        }
    }
}

#[derive(Debug, Clone, PartialEq, uniffi::Record)]
pub struct FfiModelParams {
    pub sampling: FfiSamplingPolicy,
    pub reasoning_effort: Option<FfiReasoningEffort>,
    pub model_chat_naming_enabled: Option<bool>,
    pub date_time_tool_enabled: Option<bool>,
    pub chart_tool_enabled: Option<bool>,
}

impl From<FfiModelParams> for ModelParams {
    fn from(value: FfiModelParams) -> Self {
        Self {
            sampling: value.sampling.into(),
            reasoning_effort: value.reasoning_effort.map(Into::into),
            model_chat_naming_enabled: value.model_chat_naming_enabled,
            date_time_tool_enabled: value.date_time_tool_enabled,
            chart_tool_enabled: value.chart_tool_enabled,
        }
    }
}

#[derive(Debug, Clone, PartialEq, uniffi::Record)]
pub struct FfiRunStatsSection {
    pub duration: f64,
    pub tokens_count: u32,
    pub tokens_per_second: f64,
}

impl From<RunStatsSection> for FfiRunStatsSection {
    fn from(value: RunStatsSection) -> Self {
        Self {
            duration: value.duration,
            tokens_count: value.tokens_count,
            tokens_per_second: value.tokens_per_second,
        }
    }
}

#[derive(Debug, Clone, PartialEq, uniffi::Record)]
pub struct FfiTotalStats {
    pub duration: f64,
    pub tokens_count_input: u32,
    pub tokens_count_output: u32,
}

impl From<TotalStats> for FfiTotalStats {
    fn from(value: TotalStats) -> Self {
        Self {
            duration: value.duration,
            tokens_count_input: value.tokens_count_input,
            tokens_count_output: value.tokens_count_output,
        }
    }
}

#[derive(Debug, Clone, PartialEq, uniffi::Record)]
pub struct FfiSessionOutputStats {
    pub prefill_stats: FfiRunStatsSection,
    pub generate_stats: FfiRunStatsSection,
    pub total_stats: FfiTotalStats,
    pub tokens_per_forward_pass: Option<f64>,
}

impl From<uzu_app_core::SessionOutputStats> for FfiSessionOutputStats {
    fn from(value: uzu_app_core::SessionOutputStats) -> Self {
        Self {
            prefill_stats: value.prefill_stats.into(),
            generate_stats: value.generate_stats.into(),
            total_stats: value.total_stats.into(),
            tokens_per_forward_pass: value.tokens_per_forward_pass,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, uniffi::Enum)]
pub enum FfiChartType {
    Bar,
    Line,
    Scatter,
    Bubble,
    Pie,
    Doughnut,
    Radar,
    PolarArea,
}

impl From<ChartType> for FfiChartType {
    fn from(value: ChartType) -> Self {
        match value {
            ChartType::Bar => Self::Bar,
            ChartType::Line => Self::Line,
            ChartType::Scatter => Self::Scatter,
            ChartType::Bubble => Self::Bubble,
            ChartType::Pie => Self::Pie,
            ChartType::Doughnut => Self::Doughnut,
            ChartType::Radar => Self::Radar,
            ChartType::PolarArea => Self::PolarArea,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, uniffi::Enum)]
pub enum FfiChartHeight {
    Small,
    Medium,
    Big,
}

impl From<ChartHeight> for FfiChartHeight {
    fn from(value: ChartHeight) -> Self {
        match value {
            ChartHeight::Small => Self::Small,
            ChartHeight::Medium => Self::Medium,
            ChartHeight::Big => Self::Big,
        }
    }
}

#[derive(Debug, Clone, PartialEq, uniffi::Record)]
pub struct FfiChartPoint {
    pub x: f64,
    pub y: f64,
    pub r: Option<f64>,
}

impl From<ChartPoint> for FfiChartPoint {
    fn from(value: ChartPoint) -> Self {
        Self {
            x: value.x,
            y: value.y,
            r: value.r,
        }
    }
}

#[derive(Debug, Clone, PartialEq, uniffi::Enum)]
pub enum FfiChartDatum {
    Number {
        value: f64,
    },
    Point {
        point: FfiChartPoint,
    },
}

impl From<ChartDatum> for FfiChartDatum {
    fn from(value: ChartDatum) -> Self {
        match value {
            ChartDatum::Number(value) => Self::Number {
                value,
            },
            ChartDatum::Point(point) => Self::Point {
                point: point.into(),
            },
        }
    }
}

#[derive(Debug, Clone, PartialEq, uniffi::Record)]
pub struct FfiChartDataset {
    pub label: String,
    pub data: Vec<FfiChartDatum>,
}

impl From<ChartDataset> for FfiChartDataset {
    fn from(value: ChartDataset) -> Self {
        Self {
            label: value.label,
            data: value.data.into_iter().map(Into::into).collect(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, uniffi::Record)]
pub struct FfiChartSpec {
    pub kind: FfiChartType,
    pub title: String,
    pub height: Option<FfiChartHeight>,
    pub labels: Option<Vec<String>>,
    pub datasets: Vec<FfiChartDataset>,
    pub x_label: Option<String>,
    pub y_label: Option<String>,
}

impl From<ChartSpec> for FfiChartSpec {
    fn from(value: ChartSpec) -> Self {
        Self {
            kind: value.kind.into(),
            title: value.title,
            height: value.height.map(Into::into),
            labels: value.labels,
            datasets: value.datasets.into_iter().map(Into::into).collect(),
            x_label: value.x_label,
            y_label: value.y_label,
        }
    }
}

#[derive(Debug, Clone, PartialEq, uniffi::Enum)]
pub enum FfiTranscriptItem {
    Thinking {
        text: String,
        completed: bool,
    },
    Text {
        text: String,
    },
    Chart {
        chart: FfiChartSpec,
    },
    ToolCall {
        name: String,
        called: bool,
        failed: bool,
    },
}

impl From<TranscriptItem> for FfiTranscriptItem {
    fn from(value: TranscriptItem) -> Self {
        match value {
            TranscriptItem::Thinking {
                text,
                completed,
            } => Self::Thinking {
                text,
                completed,
            },
            TranscriptItem::Text {
                text,
            } => Self::Text {
                text,
            },
            TranscriptItem::Chart {
                chart,
            } => Self::Chart {
                chart: chart.into(),
            },
            TranscriptItem::ToolCall {
                name,
                called,
                failed,
            } => Self::ToolCall {
                name,
                called,
                failed,
            },
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct FfiParsedTextSnapshot {
    pub chain_of_thought: Option<String>,
    pub response: Option<String>,
}

impl From<ParsedTextSnapshot> for FfiParsedTextSnapshot {
    fn from(value: ParsedTextSnapshot) -> Self {
        Self {
            chain_of_thought: value.chain_of_thought,
            response: value.response,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct FfiMathExpression {
    pub raw_latex: String,
    pub display_mode: bool,
    pub readable_text: String,
    pub nodes_json: String,
}

impl From<MathExpression> for FfiMathExpression {
    fn from(value: MathExpression) -> Self {
        let nodes_json = serde_json::to_string(&value.nodes).unwrap_or_else(|_| "[]".to_string());
        Self {
            raw_latex: value.raw_latex,
            display_mode: value.display_mode,
            readable_text: value.readable_text,
            nodes_json,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, uniffi::Enum)]
pub enum FfiMessageSender {
    User,
    Assistant,
}

impl From<MessageSender> for FfiMessageSender {
    fn from(value: MessageSender) -> Self {
        match value {
            MessageSender::User => Self::User,
            MessageSender::Assistant => Self::Assistant,
        }
    }
}

#[derive(Debug, Clone, PartialEq, uniffi::Record)]
pub struct FfiMessageRowViewModel {
    pub id: String,
    pub sender: FfiMessageSender,
    pub model_name: Option<String>,
    pub timestamp_ms: i64,
    pub text: String,
    pub document_json: String,
    pub reasoning_text: Option<String>,
    pub transcript: Vec<FfiTranscriptItem>,
    pub stats: Option<FfiSessionOutputStats>,
    pub version_index: u64,
    pub version_count: u64,
    pub attachment_hashes: Vec<String>,
    pub error: Option<String>,
}

impl From<MessageRowViewModel> for FfiMessageRowViewModel {
    fn from(value: MessageRowViewModel) -> Self {
        let document_json = serde_json::to_string(&value.document).unwrap_or_else(|_| r#"{"blocks":[]}"#.to_string());
        Self {
            id: value.id,
            sender: value.sender.into(),
            model_name: value.model_name,
            timestamp_ms: value.timestamp_ms,
            text: value.text,
            document_json,
            reasoning_text: value.reasoning_text,
            transcript: value.transcript.into_iter().map(Into::into).collect(),
            stats: value.stats.map(Into::into),
            version_index: value.version_index as u64,
            version_count: value.version_count as u64,
            attachment_hashes: value.attachment_hashes,
            error: value.error,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct FfiConversationSummary {
    pub id: String,
    pub title: String,
    pub model_repo_id: Option<String>,
    pub model_name: Option<String>,
    pub created_at_ms: i64,
    pub updated_at_ms: i64,
    pub message_count: u64,
}

impl From<ConversationSummary> for FfiConversationSummary {
    fn from(value: ConversationSummary) -> Self {
        Self {
            id: value.id,
            title: value.title,
            model_repo_id: value.model_repo_id,
            model_name: value.model_name,
            created_at_ms: value.created_at_ms,
            updated_at_ms: value.updated_at_ms,
            message_count: value.message_count as u64,
        }
    }
}

#[derive(Debug, Clone, PartialEq, uniffi::Record)]
pub struct FfiChatThreadViewModel {
    pub id: String,
    pub title: String,
    pub model_repo_id: Option<String>,
    pub model_name: Option<String>,
    pub is_generating: bool,
    pub cat_state: FfiCatState,
    pub messages: Vec<FfiMessageRowViewModel>,
    pub finish_reason: Option<String>,
}

impl From<ChatThreadViewModel> for FfiChatThreadViewModel {
    fn from(value: ChatThreadViewModel) -> Self {
        Self {
            id: value.id,
            title: value.title,
            model_repo_id: value.model_repo_id,
            model_name: value.model_name,
            is_generating: value.is_generating,
            cat_state: value.cat_state.into(),
            messages: value.messages.into_iter().map(Into::into).collect(),
            finish_reason: value.finish_reason.map(|r| format!("{r:?}")),
        }
    }
}

#[derive(Debug, Clone, PartialEq, uniffi::Record)]
pub struct FfiModelFamilyGroup {
    pub id: String,
    pub name: String,
    pub vendor: String,
    pub model_repo_ids: Vec<String>,
}

impl From<ModelFamilyGroup> for FfiModelFamilyGroup {
    fn from(value: ModelFamilyGroup) -> Self {
        Self {
            id: value.id,
            name: value.name,
            vendor: value.vendor,
            model_repo_ids: value.model_repo_ids,
        }
    }
}

#[derive(Debug, Clone, PartialEq, uniffi::Record)]
pub struct FfiCatalogModelRowViewModel {
    pub identifier: String,
    pub repo_id: String,
    pub name: String,
    pub short_name: String,
    pub variant_badge: Option<String>,
    pub family_id: String,
    pub family_name: String,
    pub vendor: String,
    pub size_bytes: Option<u64>,
    pub size_label: Option<String>,
    pub param_size: Option<i64>,
    pub quantization: Option<String>,
    pub quantization_bits: Option<u32>,
    pub is_on_device: bool,
    pub is_remote: bool,
    pub is_downloadable: bool,
    pub reasoning: FfiReasoningSupport,
    pub supports_tools: bool,
    pub supports_vision: bool,
    pub download_phase: FfiDownloadPhase,
    pub downloaded_bytes: u64,
    pub total_bytes: u64,
    pub download_error: Option<String>,
    pub is_ready: bool,
}

impl From<CatalogModelRowViewModel> for FfiCatalogModelRowViewModel {
    fn from(value: CatalogModelRowViewModel) -> Self {
        let m = value.model;
        Self {
            identifier: m.identifier,
            repo_id: m.repo_id,
            name: m.name,
            short_name: m.short_name,
            variant_badge: m.variant_badge,
            family_id: m.family_id,
            family_name: m.family_name,
            vendor: m.vendor,
            size_bytes: m.size_bytes,
            size_label: value.size_label,
            param_size: m.param_size,
            quantization: m.quantization,
            quantization_bits: m.quantization_bits,
            is_on_device: m.is_on_device,
            is_remote: m.is_remote,
            is_downloadable: m.is_downloadable,
            reasoning: m.reasoning.into(),
            supports_tools: m.supports_tools,
            supports_vision: m.supports_vision,
            download_phase: m.download_phase.into(),
            downloaded_bytes: m.downloaded_bytes,
            total_bytes: m.total_bytes,
            download_error: m.download_error,
            is_ready: m.is_ready,
        }
    }
}

#[derive(Debug, Clone, PartialEq, uniffi::Record)]
pub struct FfiCatalogViewModel {
    pub seq: u64,
    pub storage_seq: u64,
    pub complete: bool,
    pub families: Vec<FfiModelFamilyGroup>,
    pub rows: Vec<FfiCatalogModelRowViewModel>,
}

impl From<CatalogViewModel> for FfiCatalogViewModel {
    fn from(value: CatalogViewModel) -> Self {
        Self {
            seq: value.seq,
            storage_seq: value.storage_seq,
            complete: value.complete,
            families: value.families.into_iter().map(Into::into).collect(),
            rows: value.rows.into_iter().map(Into::into).collect(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, uniffi::Record)]
pub struct FfiSettingsViewModel {
    pub theme: FfiThemeMode,
    pub palette: FfiThemePalette,
    pub chat_width: u32,
    pub zoom: f64,
    pub analytics_enabled: bool,
    pub model_chat_naming_enabled: Option<bool>,
    pub auto_eject_enabled: bool,
    pub auto_eject_minutes: f64,
    pub global_instructions: String,
    pub bird_best_score: u32,
    pub welcome_seen: bool,
    pub default_model_repo_id: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct FfiRuntimeSessionSnapshot {
    pub repo_id: String,
    pub identifier: String,
    pub loading: bool,
    pub ejecting: bool,
    pub active: bool,
}

impl From<RuntimeSessionSnapshot> for FfiRuntimeSessionSnapshot {
    fn from(value: RuntimeSessionSnapshot) -> Self {
        Self {
            repo_id: value.repo_id,
            identifier: value.identifier,
            loading: value.loading,
            ejecting: value.ejecting,
            active: value.active,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct FfiFooterViewModel {
    pub visible: bool,
    pub status: String,
    pub label: String,
    pub short_label: String,
    pub can_eject: bool,
    pub app_version: String,
}

impl From<FooterViewModel> for FfiFooterViewModel {
    fn from(value: FooterViewModel) -> Self {
        Self {
            visible: value.visible,
            status: value.status.to_string(),
            label: value.label,
            short_label: value.short_label,
            can_eject: value.can_eject,
            app_version: value.app_version.to_string(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct FfiDownloadEventSnapshot {
    pub seq: u64,
    pub repo_id: String,
    pub identifier: String,
    pub phase: FfiDownloadPhase,
    pub downloaded_bytes: u64,
    pub total_bytes: u64,
    pub error_message: Option<String>,
}

impl From<DownloadEventSnapshot> for FfiDownloadEventSnapshot {
    fn from(value: DownloadEventSnapshot) -> Self {
        Self {
            seq: value.seq,
            repo_id: value.repo_id,
            identifier: value.identifier,
            phase: value.phase.into(),
            downloaded_bytes: value.downloaded_bytes,
            total_bytes: value.total_bytes,
            error_message: value.error_message,
        }
    }
}

#[derive(Debug, Clone, PartialEq, uniffi::Enum)]
pub enum FfiAppEvent {
    CatalogUpdated,
    DownloadUpdated {
        snapshot: FfiDownloadEventSnapshot,
    },
    RuntimeSessionUpdated {
        snapshot: FfiRuntimeSessionSnapshot,
    },
    StreamDelta {
        chat_id: String,
        run_id: String,
        item_index: u64,
        delta: String,
    },
    StreamTranscript {
        chat_id: String,
        run_id: String,
        items: Vec<FfiTranscriptItem>,
    },
    StreamChatName {
        chat_id: String,
        run_id: String,
        title: String,
    },
    StreamFinished {
        chat_id: String,
        run_id: String,
        text: String,
        stats: FfiSessionOutputStats,
        finish_reason: Option<String>,
        parsed: Option<FfiParsedTextSnapshot>,
        chat_name: Option<String>,
        transcript: Vec<FfiTranscriptItem>,
    },
    StreamFailed {
        chat_id: String,
        run_id: String,
        error: String,
    },
    ConversationsUpdated,
    ConversationUpdated {
        chat_id: String,
    },
    SettingsUpdated,
    ZoomUpdated {
        level: f64,
    },
    StorageChanged,
}

impl From<AppEvent> for FfiAppEvent {
    fn from(value: AppEvent) -> Self {
        match value {
            AppEvent::CatalogUpdated => Self::CatalogUpdated,
            AppEvent::DownloadUpdated(snapshot) => Self::DownloadUpdated {
                snapshot: snapshot.into(),
            },
            AppEvent::RuntimeSessionUpdated(snapshot) => Self::RuntimeSessionUpdated {
                snapshot: snapshot.into(),
            },
            AppEvent::StreamDelta {
                chat_id,
                run_id,
                item_index,
                delta,
            } => Self::StreamDelta {
                chat_id,
                run_id,
                item_index: item_index as u64,
                delta,
            },
            AppEvent::StreamTranscript {
                chat_id,
                run_id,
                items,
            } => Self::StreamTranscript {
                chat_id,
                run_id,
                items: items.into_iter().map(Into::into).collect(),
            },
            AppEvent::StreamChatName {
                chat_id,
                run_id,
                title,
            } => Self::StreamChatName {
                chat_id,
                run_id,
                title,
            },
            AppEvent::StreamFinished {
                chat_id,
                run_id,
                text,
                stats,
                finish_reason,
                parsed,
                chat_name,
                transcript,
            } => Self::StreamFinished {
                chat_id,
                run_id,
                text,
                stats: stats.into(),
                finish_reason: finish_reason.map(|r| format!("{r:?}")),
                parsed: parsed.map(Into::into),
                chat_name,
                transcript: transcript.into_iter().map(Into::into).collect(),
            },
            AppEvent::StreamFailed {
                chat_id,
                run_id,
                error,
            } => Self::StreamFailed {
                chat_id,
                run_id,
                error,
            },
            AppEvent::ConversationsUpdated => Self::ConversationsUpdated,
            AppEvent::ConversationUpdated {
                chat_id,
            } => Self::ConversationUpdated {
                chat_id,
            },
            AppEvent::SettingsUpdated => Self::SettingsUpdated,
            AppEvent::ZoomUpdated {
                level,
            } => Self::ZoomUpdated {
                level,
            },
            AppEvent::StorageChanged => Self::StorageChanged,
        }
    }
}

#[derive(Debug, Clone, PartialEq, uniffi::Record)]
pub struct FfiAppEventEnvelope {
    pub seq: u64,
    pub event: FfiAppEvent,
}

impl From<AppEventEnvelope> for FfiAppEventEnvelope {
    fn from(value: AppEventEnvelope) -> Self {
        Self {
            seq: value.seq,
            event: value.event.into(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, uniffi::Record)]
pub struct FfiSendMessageRequest {
    pub run_id: String,
    pub chat_id: Option<String>,
    pub model_ref: String,
    pub user_text: String,
    pub attachment_hashes: Vec<String>,
    pub sampling_policy: Option<FfiSamplingPolicy>,
    pub reasoning_effort: Option<FfiReasoningEffort>,
    pub model_chat_naming_enabled: Option<bool>,
    pub date_time_tool_enabled: Option<bool>,
    pub chart_tool_enabled: Option<bool>,
    pub enable_tools: bool,
    pub seed: Option<i64>,
    pub persist: bool,
}

#[derive(Debug, Clone, PartialEq, uniffi::Record)]
pub struct FfiRegenerateRequest {
    pub run_id: String,
    pub chat_id: String,
    pub assistant_message_id: Option<String>,
    pub model_ref: String,
    pub sampling_policy: Option<FfiSamplingPolicy>,
    pub reasoning_effort: Option<FfiReasoningEffort>,
    pub model_chat_naming_enabled: Option<bool>,
    pub date_time_tool_enabled: Option<bool>,
    pub chart_tool_enabled: Option<bool>,
    pub enable_tools: bool,
    pub seed: Option<i64>,
}

#[derive(Debug, Clone, PartialEq, uniffi::Record)]
pub struct FfiRunCompletion {
    pub chat_id: String,
    pub run_id: String,
    pub text: String,
    pub reasoning: String,
    pub stats: FfiSessionOutputStats,
    pub finish_reason: Option<String>,
    pub chat_name: Option<String>,
}

impl From<RunCompletion> for FfiRunCompletion {
    fn from(value: RunCompletion) -> Self {
        Self {
            chat_id: value.chat_id,
            run_id: value.run_id,
            text: value.text,
            reasoning: value.reasoning,
            stats: value.stats.into(),
            finish_reason: value.finish_reason.map(|r| format!("{r:?}")),
            chat_name: value.chat_name,
        }
    }
}

#[derive(uniffi::Object)]
pub struct FfiEventStream(AsyncMutex<tokio::sync::broadcast::Receiver<AppEventEnvelope>>);

#[uniffi::export(async_runtime = "tokio")]
impl FfiEventStream {
    pub async fn next_event(&self) -> Option<FfiAppEventEnvelope> {
        let mut rx = self.0.lock().await;
        loop {
            match rx.recv().await {
                Ok(envelope) => return Some(envelope.into()),
                Err(RecvError::Lagged(_)) => continue,
                Err(RecvError::Closed) => return None,
            }
        }
    }
}

#[derive(uniffi::Object)]
pub struct FfiAppCore {
    inner: Arc<AppCore>,
}

#[uniffi::export(async_runtime = "tokio")]
impl FfiAppCore {
    #[uniffi::constructor]
    pub async fn open(local_only: bool) -> Result<Arc<Self>, FfiError> {
        Self::open_with_paths(None, None, None, local_only, false).await
    }

    #[uniffi::constructor]
    pub async fn open_with_paths(
        cache_dir: Option<String>,
        data_dir: Option<String>,
        local_model_dir: Option<String>,
        local_only: bool,
        bundled_cli_available: bool,
    ) -> Result<Arc<Self>, FfiError> {
        let inner = spawn_on_runtime(async move {
            AppCore::new(AppCoreConfig {
                path_overrides: AppPathOverrides {
                    cache_dir: cache_dir.map(PathBuf::from),
                    data_dir: data_dir.map(PathBuf::from),
                    local_model_dir: local_model_dir.map(PathBuf::from),
                },
                local_only,
                import_env: true,
                use_mirai_registry: !local_only,
                bundled_cli_available,
                extra_registries: Vec::new(),
            })
            .await
        })
        .await?;
        Ok(Arc::new(Self {
            inner,
        }))
    }

    pub fn subscribe_events(&self) -> Arc<FfiEventStream> {
        Arc::new(FfiEventStream(AsyncMutex::new(self.inner.subscribe_events())))
    }

    pub async fn catalog_view(
        &self,
        scope: FfiModelScope,
    ) -> Result<FfiCatalogViewModel, FfiError> {
        let core = Arc::clone(&self.inner);
        let view = spawn_on_runtime(async move { core.catalog_view(scope.into()).await }).await?;
        Ok(view.into())
    }

    pub async fn refresh_catalog(&self) -> Result<(), FfiError> {
        let core = Arc::clone(&self.inner);
        spawn_on_runtime(async move { core.refresh_catalog().await }).await?;
        Ok(())
    }

    pub async fn download_command(
        &self,
        reference: String,
        command: FfiDownloadCommand,
    ) -> Result<(), FfiError> {
        let core = Arc::clone(&self.inner);
        spawn_on_runtime(async move { core.download_command(&reference, command.into()).await }).await?;
        Ok(())
    }

    pub async fn suspend_downloads_for_os(&self) -> Result<Vec<String>, FfiError> {
        let core = Arc::clone(&self.inner);
        Ok(spawn_on_runtime(async move { core.suspend_downloads_for_os().await }).await?)
    }

    pub async fn resume_os_suspended_downloads(&self) -> Result<(), FfiError> {
        let core = Arc::clone(&self.inner);
        spawn_on_runtime(async move { core.resume_os_suspended_downloads().await }).await?;
        Ok(())
    }

    pub async fn runtime_snapshot(&self) -> Option<FfiRuntimeSessionSnapshot> {
        let core = Arc::clone(&self.inner);
        spawn_on_runtime(async move { core.runtime_snapshot().await }).await.map(Into::into)
    }

    pub async fn footer_view_model(
        &self,
        is_apple_host: bool,
    ) -> Result<FfiFooterViewModel, FfiError> {
        let core = Arc::clone(&self.inner);
        let footer = spawn_on_runtime(async move { core.footer_view_model(is_apple_host).await }).await?;
        Ok(footer.into())
    }

    pub async fn eject_model(&self) -> bool {
        let core = Arc::clone(&self.inner);
        spawn_on_runtime(async move { core.eject_model().await }).await
    }

    pub async fn active_sampling_defaults(&self) -> Option<FfiSamplingPolicy> {
        let core = Arc::clone(&self.inner);
        spawn_on_runtime(async move { core.active_sampling_defaults().await }).await.map(|params| {
            FfiSamplingPolicy::Stochastic {
                temperature: params.temperature,
                top_k: params.top_k,
                top_p: params.top_p,
                min_p: params.min_p,
                repetition_penalty: params.repetition_penalty,
                suffix_repetition_length: params.suffix_repetition_length,
            }
        })
    }

    pub fn list_conversations(&self) -> Result<Vec<FfiConversationSummary>, FfiError> {
        Ok(self.inner.list_conversations()?.into_iter().map(Into::into).collect())
    }

    pub fn create_conversation(
        &self,
        id: Option<String>,
        title: Option<String>,
        model_repo_id: Option<String>,
        model_name: Option<String>,
    ) -> Result<FfiConversationSummary, FfiError> {
        Ok(self.inner.create_conversation(id, title, model_repo_id, model_name)?.summary().into())
    }

    pub fn chat_thread_view(
        &self,
        id: String,
        is_generating: bool,
        cat_state: FfiCatState,
    ) -> Result<Option<FfiChatThreadViewModel>, FfiError> {
        Ok(self.inner.chat_thread_view(&id, is_generating, cat_state.into())?.map(Into::into))
    }

    pub fn rename_conversation(
        &self,
        id: String,
        title: String,
    ) -> Result<FfiConversationSummary, FfiError> {
        Ok(self.inner.rename_conversation(&id, title)?.summary().into())
    }

    pub fn select_message_version(
        &self,
        chat_id: String,
        message_id: String,
        version_index: u64,
    ) -> Result<(), FfiError> {
        self.inner.select_message_version(&chat_id, &message_id, version_index as usize)?;
        Ok(())
    }

    pub fn delete_conversation(
        &self,
        id: String,
    ) -> Result<(), FfiError> {
        Ok(self.inner.delete_conversation(&id)?)
    }

    pub fn clear_conversations(&self) -> Result<(), FfiError> {
        Ok(self.inner.clear_conversations()?)
    }

    pub fn store_attachment(
        &self,
        bytes: Vec<u8>,
    ) -> Result<String, FfiError> {
        Ok(self.inner.store_attachment(&bytes)?)
    }

    pub fn load_attachment(
        &self,
        hash: String,
    ) -> Result<Vec<u8>, FfiError> {
        Ok(self.inner.load_attachment(&hash)?)
    }

    pub fn export_chat_markdown(
        &self,
        id: String,
    ) -> Result<Option<String>, FfiError> {
        Ok(self.inner.export_chat_markdown(&id)?)
    }

    pub fn export_all_chats_zip(&self) -> Result<Option<Vec<u8>>, FfiError> {
        Ok(self.inner.export_all_chats_zip()?)
    }

    pub async fn send_message(
        &self,
        request: FfiSendMessageRequest,
    ) -> Result<FfiRunCompletion, FfiError> {
        let core = Arc::clone(&self.inner);
        let completion = spawn_on_runtime(async move {
            core.send_message(SendMessageRequest {
                run_id: request.run_id,
                chat_id: request.chat_id,
                model_ref: request.model_ref,
                user_text: request.user_text,
                attachment_hashes: request.attachment_hashes,
                sampling_policy: request.sampling_policy.map(Into::into),
                reasoning_effort: request.reasoning_effort.map(Into::into),
                model_chat_naming_enabled: request.model_chat_naming_enabled,
                date_time_tool_enabled: request.date_time_tool_enabled,
                chart_tool_enabled: request.chart_tool_enabled,
                enable_tools: request.enable_tools,
                seed: request.seed,
                persist: request.persist,
            })
            .await
        })
        .await?;
        Ok(completion.into())
    }

    pub async fn regenerate_message(
        &self,
        request: FfiRegenerateRequest,
    ) -> Result<FfiRunCompletion, FfiError> {
        let core = Arc::clone(&self.inner);
        let completion = spawn_on_runtime(async move {
            core.regenerate_message(RegenerateRequest {
                run_id: request.run_id,
                chat_id: request.chat_id,
                assistant_message_id: request.assistant_message_id,
                model_ref: request.model_ref,
                sampling_policy: request.sampling_policy.map(Into::into),
                reasoning_effort: request.reasoning_effort.map(Into::into),
                model_chat_naming_enabled: request.model_chat_naming_enabled,
                date_time_tool_enabled: request.date_time_tool_enabled,
                chart_tool_enabled: request.chart_tool_enabled,
                enable_tools: request.enable_tools,
                seed: request.seed,
            })
            .await
        })
        .await?;
        Ok(completion.into())
    }

    pub fn cancel_run(
        &self,
        run_id: String,
    ) {
        self.inner.cancel_run(&run_id);
    }

    pub fn settings_view_model(
        &self,
        system_dark: bool,
    ) -> Result<FfiSettingsViewModel, FfiError> {
        let raw = self.inner.load_settings()?;
        let vm = SettingsViewModel::from_settings(&raw, system_dark);
        Ok(FfiSettingsViewModel {
            theme: vm.theme.into(),
            palette: vm.palette.into(),
            chat_width: vm.chat_width,
            zoom: vm.zoom,
            analytics_enabled: vm.analytics_enabled,
            model_chat_naming_enabled: vm.model_chat_naming_enabled,
            auto_eject_enabled: vm.auto_eject_enabled,
            auto_eject_minutes: vm.auto_eject_minutes,
            global_instructions: vm.global_instructions,
            bird_best_score: raw.bird_best_score,
            welcome_seen: raw.welcome_seen,
            default_model_repo_id: raw.default_model_repo_id,
        })
    }

    pub fn patch_settings_json(
        &self,
        patch_json: String,
    ) -> Result<(), FfiError> {
        let parsed: serde_json::Value = serde_json::from_str(&patch_json).map_err(|err| FfiError::InvalidInput {
            message: err.to_string(),
        })?;
        let obj = parsed.as_object().ok_or_else(|| FfiError::InvalidInput {
            message: "settings patch must be a JSON object".to_string(),
        })?;
        self.inner.patch_settings_json(obj.clone())?;
        Ok(())
    }

    pub fn set_model_params(
        &self,
        repo_id: String,
        params: Option<FfiModelParams>,
    ) -> Result<(), FfiError> {
        self.inner.set_model_params(&repo_id, params.map(Into::into))?;
        Ok(())
    }

    pub fn model_params_json(
        &self,
        repo_id: String,
    ) -> Result<Option<String>, FfiError> {
        let settings = self.inner.load_settings()?;
        Ok(settings.model_params.get(&repo_id).and_then(|params| serde_json::to_string(params).ok()))
    }

    pub fn step_zoom(
        &self,
        step: FfiZoomStep,
    ) -> Result<f64, FfiError> {
        Ok(self.inner.step_zoom(step.into())?)
    }

    pub fn record_bird_score(
        &self,
        score: u32,
    ) -> Result<u32, FfiError> {
        Ok(self.inner.record_bird_score(score)?)
    }

    pub fn next_greeting(
        &self,
        seed: u64,
    ) -> Result<crate::cat_controller::FfiChatGreeting, FfiError> {
        Ok(self.inner.next_greeting(seed)?.into())
    }

    pub fn cli_status(&self) -> FfiCliInstallStatus {
        self.inner.cli_status().into()
    }

    pub fn install_cli(&self) -> Result<FfiCliInstallOutcome, FfiError> {
        Ok(self.inner.install_cli()?.into())
    }

    pub async fn cleanup_preview(
        &self,
        extra_skip_ids: Vec<String>,
    ) -> FfiCleanupPreview {
        let core = Arc::clone(&self.inner);
        spawn_on_runtime(async move { core.cleanup_preview(&extra_skip_ids).await }).await.into()
    }

    pub async fn cleanup_execute(
        &self,
        categories: Vec<FfiCleanupCategory>,
        extra_skip_ids: Vec<String>,
    ) -> Result<FfiCleanupResult, FfiError> {
        let core = Arc::clone(&self.inner);
        let mapped: Vec<CleanupCategory> = categories.into_iter().map(Into::into).collect();
        let res = spawn_on_runtime(async move { core.cleanup_execute(&mapped, &extra_skip_ids).await }).await?;
        Ok(res.into())
    }

    pub fn read_logs(&self) -> Result<String, FfiError> {
        Ok(self.inner.read_logs()?)
    }

    pub fn clear_logs(&self) -> Result<(), FfiError> {
        Ok(self.inner.clear_logs()?)
    }

    pub fn parse_markdown_json(
        &self,
        text: String,
    ) -> String {
        let doc: MarkdownDocument = parse_markdown(&text);
        serde_json::to_string(&doc).unwrap_or_else(|_| r#"{"blocks":[]}"#.to_string())
    }

    pub fn icon_vector_spec(
        &self,
        icon: FfiIconId,
    ) -> FfiIconVectorSpec {
        icon_spec(icon.into()).into()
    }
}

#[uniffi::export]
pub fn ffi_icon_vector_spec(icon: FfiIconId) -> FfiIconVectorSpec {
    icon_spec(icon.into()).into()
}

#[uniffi::export]
pub fn ffi_theme_palette(
    mode: FfiThemeMode,
    system_dark: bool,
) -> FfiThemePalette {
    ThemePalette::resolve(mode.into(), system_dark).into()
}

#[uniffi::export]
pub fn ffi_parse_markdown_json(text: String) -> String {
    serde_json::to_string(&parse_markdown(&text)).unwrap_or_else(|_| r#"{"blocks":[]}"#.to_string())
}
