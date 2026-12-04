use std::{
    collections::HashSet,
    sync::{Arc, Mutex},
    time::Instant,
};

use tokio::runtime::{Builder, Runtime};
use uzu_app_core::{
    AppCore, AppCoreConfig, AppEvent, BirdGamePhase, BirdGameState, CatAnimator, CatPetPhysics, CatSettings,
    CatStateId, CatalogViewModel, ChatGreeting, ChatThreadViewModel, CleanupCategory, CleanupPreview,
    ConversationSummary, DownloadCommand, FooterViewModel, PetTransform, ReasoningEffort, RegenerateRequest,
    SamplingPolicyPayload, SendMessageRequest, SettingsViewModel, ThemeMode, ThemePalette, TranscriptItem, ZoomStep,
    model_reasoning_support, reasoning_options, resolve_requested_effort,
};
use windows::Win32::{
    Foundation::{HWND, LPARAM, WPARAM},
    UI::WindowsAndMessaging::{PostMessageW, WM_APP},
};

use crate::error::WindowsAppResult;

pub const WM_APP_WAKEUP: u32 = WM_APP + 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Route {
    Welcome,
    Chat,
    Models,
    Settings,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FocusTarget {
    Composer,
    SidebarSearch,
    ModelsSearch,
    GlobalInstructions,
}

#[derive(Debug, Clone)]
pub struct LiveStreamDraft {
    pub chat_id: String,
    pub run_id: String,
    pub items: Vec<TranscriptItem>,
    pub text: String,
}

#[derive(Debug, Clone, PartialEq)]
pub enum UiAction {
    ToggleSidebar,
    MinimizeWindow,
    MaximizeWindow,
    CloseWindow,
    Navigate(Route),
    NewChat,
    CompleteWelcome,
    ToggleWelcomeAnalytics,
    SelectChat(String),
    DeleteChat(String),
    ToggleBirdGame,
    BirdFlapOrReset,
    FocusInput(FocusTarget),
    PickAttachment,
    RemoveAttachment(String),
    ToggleModelPicker,
    SelectModel(String),
    ToggleSamplingPopover,
    SelectReasoningEffort(Option<ReasoningEffort>),
    SetSamplingGreedy(bool),
    ToggleTools,
    SendOrStop,
    SelectMessageVersion {
        message_id: String,
        version_index: usize,
    },
    RegenerateMessage(Option<String>),
    ToggleReasoningExpanded(String),
    CopyCodeBlock(String),
    DownloadAction {
        repo_id: String,
        command: DownloadCommand,
    },
    RefreshCatalog,
    EjectModel,
    SetTheme(ThemeMode),
    StepZoom(ZoomStep),
    ToggleAnalytics,
    ToggleAutoEject,
    StepAutoEjectMinutes(i32),
    SaveGlobalInstructions,
    RefreshCleanupPreview,
    ExecuteCleanup(Vec<CleanupCategory>),
    ExportChatsZip,
    ExportLogsFile,
}

#[derive(Debug, Clone)]
pub struct HitBox {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
    pub action: UiAction,
}

impl HitBox {
    pub fn contains(
        &self,
        px: f32,
        py: f32,
    ) -> bool {
        px >= self.x && px <= self.x + self.w && py >= self.y && py <= self.y + self.h
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct RectF {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
}

impl RectF {
    pub fn contains(
        self,
        px: f32,
        py: f32,
    ) -> bool {
        px >= self.x && px <= self.x + self.w && py >= self.y && py <= self.y + self.h
    }
}

pub enum DeferredHostCommand {
    PickAttachments,
    ExportZip {
        suggested_name: String,
        bytes: Vec<u8>,
    },
    ExportLogs {
        suggested_name: String,
        text: String,
    },
    CopyToClipboard(String),
    Minimize,
    ToggleMaximize,
    Close,
    ApplyWindowTheme(bool),
}

pub struct SharedUiModel {
    pub is_ready: bool,
    pub startup_error: Option<String>,
    pub route: Route,
    pub sidebar_open: bool,
    pub system_dark: bool,
    pub palette: ThemePalette,
    pub settings: SettingsViewModel,
    pub welcome_analytics: bool,
    pub conversations: Vec<ConversationSummary>,
    pub active_chat_id: Option<String>,
    pub active_thread: Option<ChatThreadViewModel>,
    pub live_stream: Option<LiveStreamDraft>,
    pub catalog: Option<CatalogViewModel>,
    pub footer: Option<FooterViewModel>,
    pub selected_model_repo_id: Option<String>,
    pub selected_effort: Option<ReasoningEffort>,
    pub sampling_greedy: bool,
    pub enable_tools: bool,
    pub active_run_id: Option<String>,
    pub greeting: Option<ChatGreeting>,
    pub cleanup_preview: Option<CleanupPreview>,
    pub bird_best_score: u32,
    pub banner_message: Option<String>,
}

impl SharedUiModel {
    fn new(system_dark: bool) -> Self {
        Self {
            is_ready: false,
            startup_error: None,
            route: Route::Welcome,
            sidebar_open: true,
            system_dark,
            palette: ThemePalette::resolve(ThemeMode::System, system_dark),
            settings: SettingsViewModel {
                theme: ThemeMode::System,
                palette: ThemePalette::resolve(ThemeMode::System, system_dark),
                chat_width: uzu_app_core::CHAT_WIDTH_MEDIUM,
                zoom: 1.0,
                analytics_enabled: false,
                model_chat_naming_enabled: None,
                auto_eject_enabled: true,
                auto_eject_minutes: 15.0,
                global_instructions: String::new(),
            },
            welcome_analytics: false,
            conversations: Vec::new(),
            active_chat_id: None,
            active_thread: None,
            live_stream: None,
            catalog: None,
            footer: None,
            selected_model_repo_id: None,
            selected_effort: None,
            sampling_greedy: false,
            enable_tools: true,
            active_run_id: None,
            greeting: None,
            cleanup_preview: None,
            bird_best_score: 0,
            banner_message: None,
        }
    }
}

pub struct AppController {
    runtime: Arc<Runtime>,
    core: Arc<Mutex<Option<Arc<AppCore>>>>,
    pub model: Arc<Mutex<SharedUiModel>>,
    hwnd: HWND,
    pub focus: FocusTarget,
    pub composer_text: String,
    pub sidebar_search: String,
    pub models_search: String,
    pub instructions_draft: String,
    pub pending_attachments: Vec<(String, String)>,
    pub show_model_picker: bool,
    pub show_sampling_popover: bool,
    pub expanded_reasoning: HashSet<String>,
    pub bird_game_active: bool,
    pub bird_game: BirdGameState,
    pub cat_settings: CatSettings,
    pub cat_animator: CatAnimator,
    pub cat_pet: CatPetPhysics,
    pub last_pet_transform: PetTransform,
    pub last_tick: Instant,
    pub thread_scroll_y: f32,
    pub sidebar_scroll_y: f32,
    pub models_scroll_y: f32,
    pub settings_scroll_y: f32,
    pub hit_boxes: Vec<HitBox>,
    pub caption_rects: Vec<RectF>,
    pub maximize_button_rect: Option<RectF>,
    pub cat_rect: Option<RectF>,
    pub bird_arena_rect: Option<RectF>,
    pub thread_rect: Option<RectF>,
    pub sidebar_rect: Option<RectF>,
    pub main_rect: Option<RectF>,
    pub pointer_pos: [f32; 2],
    pub hovered_hit: Option<usize>,
    pub deferred_commands: Vec<DeferredHostCommand>,
}

impl AppController {
    pub fn new(
        hwnd: HWND,
        system_dark: bool,
    ) -> WindowsAppResult<Self> {
        let runtime = Arc::new(Builder::new_multi_thread().enable_all().thread_name("uzu-windows").build()?);
        let model = Arc::new(Mutex::new(SharedUiModel::new(system_dark)));
        let core_slot = Arc::new(Mutex::new(None));

        let cat_settings = CatSettings::default().for_size(120.0);
        let mut cat_pet = CatPetPhysics::default();
        let last_pet_transform = cat_pet.step(0.0);
        let controller = Self {
            runtime: Arc::clone(&runtime),
            core: Arc::clone(&core_slot),
            model: Arc::clone(&model),
            hwnd,
            focus: FocusTarget::Composer,
            composer_text: String::new(),
            sidebar_search: String::new(),
            models_search: String::new(),
            instructions_draft: String::new(),
            pending_attachments: Vec::new(),
            show_model_picker: false,
            show_sampling_popover: false,
            expanded_reasoning: HashSet::new(),
            bird_game_active: false,
            bird_game: BirdGameState::new(0),
            cat_settings: cat_settings.clone(),
            cat_animator: CatAnimator::new(cat_settings),
            cat_pet,
            last_pet_transform,
            last_tick: Instant::now(),
            thread_scroll_y: 0.0,
            sidebar_scroll_y: 0.0,
            models_scroll_y: 0.0,
            settings_scroll_y: 0.0,
            hit_boxes: Vec::new(),
            caption_rects: Vec::new(),
            maximize_button_rect: None,
            cat_rect: None,
            bird_arena_rect: None,
            thread_rect: None,
            sidebar_rect: None,
            main_rect: None,
            pointer_pos: [-1.0, -1.0],
            hovered_hit: None,
            deferred_commands: Vec::new(),
        };

        controller.spawn_bootstrap(system_dark);
        Ok(controller)
    }

    fn post_wakeup(&self) {
        post_wakeup_to(self.hwnd);
    }

    fn spawn_bootstrap(
        &self,
        system_dark: bool,
    ) {
        let runtime = Arc::clone(&self.runtime);
        let core_slot = Arc::clone(&self.core);
        let model = Arc::clone(&self.model);
        let hwnd_raw = self.hwnd.0 as usize;

        runtime.spawn(async move {
            match AppCore::new(AppCoreConfig::default()).await {
                Ok(core) => {
                    *core_slot.lock().expect("core lock poisoned") = Some(Arc::clone(&core));
                    let mut rx = core.subscribe_events();
                    reload_snapshot(&core, &model, system_dark).await;
                    post_wakeup_raw(hwnd_raw);

                    while let Ok(env) = rx.recv().await {
                        handle_core_event(&core, &model, env.event).await;
                        post_wakeup_raw(hwnd_raw);
                    }
                },
                Err(err) => {
                    let mut guard = model.lock().expect("model lock poisoned");
                    guard.startup_error = Some(err.to_string());
                    post_wakeup_raw(hwnd_raw);
                },
            }
        });
    }

    pub fn sync_from_model(&mut self) {
        let m = self.model.lock().expect("model lock poisoned");
        if self.instructions_draft.is_empty() && !m.settings.global_instructions.is_empty() {
            self.instructions_draft = m.settings.global_instructions.clone();
        }
        if m.bird_best_score > self.bird_game.best_score {
            self.bird_game.best_score = m.bird_best_score;
        }
    }

    pub fn step_animations(&mut self) {
        let now = Instant::now();
        let dt = now.duration_since(self.last_tick).as_secs_f32().clamp(0.0, 0.064);
        self.last_tick = now;

        let target_cat = {
            let m = self.model.lock().expect("model lock poisoned");
            if self.bird_game_active {
                CatStateId::Watch
            } else if !m.is_ready {
                CatStateId::Loading
            } else if m.route == Route::Welcome {
                CatStateId::Welcome
            } else if m.active_run_id.is_some() {
                CatStateId::Thinking
            } else if m.catalog.as_ref().is_some_and(|c| c.rows.iter().any(|r| r.model.is_ready)) {
                CatStateId::Ready
            } else {
                CatStateId::Resting
            }
        };

        self.cat_animator.set_state(target_cat);
        self.cat_animator.step(dt);
        self.last_pet_transform = self.cat_pet.step(dt);

        if self.bird_game_active {
            let increased = self.bird_game.step(dt);
            if increased {
                let score = self.bird_game.best_score;
                self.record_bird_score(score);
            }
        }
    }

    pub fn handle_mouse_move(
        &mut self,
        x: f32,
        y: f32,
    ) {
        self.pointer_pos = [x, y];
        self.hovered_hit = self.hit_boxes.iter().rposition(|b| b.contains(x, y));

        if let Some(rect) = self.cat_rect
            && rect.w > 1.0
            && rect.h > 1.0
        {
            if rect.contains(x, y) {
                let nx = ((x - rect.x) / rect.w) * 2.0 - 1.0;
                let ny = ((y - rect.y) / rect.h) * 2.0 - 1.0;
                self.cat_animator.set_pointer(nx, ny);
                self.cat_pet.pointer_move(x - rect.x, rect.w);
            } else {
                self.cat_animator.set_look_at(None);
                self.cat_pet.pointer_leave();
            }
        }
    }

    pub fn handle_left_click(
        &mut self,
        x: f32,
        y: f32,
    ) {
        self.pointer_pos = [x, y];
        if let Some(hit) = self.hit_boxes.iter().rev().find(|b| b.contains(x, y)).cloned() {
            self.dispatch_action(hit.action);
            return;
        }
        if let Some(rect) = self.cat_rect
            && rect.contains(x, y)
        {
            let nx = ((x - rect.x) / rect.w.max(1.0)) * 2.0 - 1.0;
            self.cat_pet.trigger_pet(nx);
            return;
        }
        if self.bird_game_active
            && let Some(rect) = self.bird_arena_rect
            && rect.contains(x, y)
        {
            self.dispatch_action(UiAction::BirdFlapOrReset);
            return;
        }
        if self.show_model_picker || self.show_sampling_popover {
            self.show_model_picker = false;
            self.show_sampling_popover = false;
        }
    }

    pub fn handle_mouse_wheel(
        &mut self,
        x: f32,
        y: f32,
        delta: f32,
    ) {
        let step = delta * 0.45;
        if let Some(rect) = self.sidebar_rect
            && rect.contains(x, y)
        {
            self.sidebar_scroll_y = (self.sidebar_scroll_y - step).max(0.0);
            return;
        }
        let route = self.model.lock().expect("model lock poisoned").route;
        match route {
            Route::Chat => self.thread_scroll_y = (self.thread_scroll_y - step).max(0.0),
            Route::Models => self.models_scroll_y = (self.models_scroll_y - step).max(0.0),
            Route::Settings => self.settings_scroll_y = (self.settings_scroll_y - step).max(0.0),
            Route::Welcome => {},
        }
    }

    pub fn handle_char_input(
        &mut self,
        ch: char,
    ) {
        if ch.is_control() {
            return;
        }
        match self.focus {
            FocusTarget::Composer => self.composer_text.push(ch),
            FocusTarget::SidebarSearch => self.sidebar_search.push(ch),
            FocusTarget::ModelsSearch => self.models_search.push(ch),
            FocusTarget::GlobalInstructions => self.instructions_draft.push(ch),
        }
    }

    pub fn handle_text_paste(
        &mut self,
        text: &str,
    ) {
        match self.focus {
            FocusTarget::Composer => self.composer_text.push_str(text),
            FocusTarget::SidebarSearch => self.sidebar_search.push_str(text),
            FocusTarget::ModelsSearch => self.models_search.push_str(text),
            FocusTarget::GlobalInstructions => self.instructions_draft.push_str(text),
        }
    }

    pub fn handle_backspace(&mut self) {
        match self.focus {
            FocusTarget::Composer => {
                self.composer_text.pop();
            },
            FocusTarget::SidebarSearch => {
                self.sidebar_search.pop();
            },
            FocusTarget::ModelsSearch => {
                self.models_search.pop();
            },
            FocusTarget::GlobalInstructions => {
                self.instructions_draft.pop();
            },
        }
    }

    pub fn active_text(&self) -> &str {
        match self.focus {
            FocusTarget::Composer => &self.composer_text,
            FocusTarget::SidebarSearch => &self.sidebar_search,
            FocusTarget::ModelsSearch => &self.models_search,
            FocusTarget::GlobalInstructions => &self.instructions_draft,
        }
    }

    pub fn attach_files(
        &mut self,
        paths: &[std::path::PathBuf],
    ) {
        let Some(core) = self.core.lock().expect("core lock poisoned").clone() else {
            return;
        };
        for path in paths {
            let name = path.file_name().and_then(|s| s.to_str()).unwrap_or("file").to_string();
            match std::fs::read(path) {
                Ok(bytes) => match core.store_attachment(&bytes) {
                    Ok(hash) => self.pending_attachments.push((hash, name)),
                    Err(err) => {
                        self.model.lock().expect("model lock poisoned").banner_message = Some(err.to_string());
                    },
                },
                Err(err) => {
                    self.model.lock().expect("model lock poisoned").banner_message = Some(err.to_string());
                },
            }
        }
        self.post_wakeup();
    }

    pub fn update_system_dark(
        &mut self,
        system_dark: bool,
    ) {
        let palette = {
            let mut m = self.model.lock().expect("model lock poisoned");
            m.system_dark = system_dark;
            m.palette = ThemePalette::resolve(m.settings.theme, system_dark);
            m.palette
        };
        self.deferred_commands.push(DeferredHostCommand::ApplyWindowTheme(palette.is_dark));
    }

    pub fn dispatch_action(
        &mut self,
        action: UiAction,
    ) {
        match action {
            UiAction::ToggleSidebar => {
                let mut m = self.model.lock().expect("model lock poisoned");
                m.sidebar_open = !m.sidebar_open;
            },
            UiAction::MinimizeWindow => self.deferred_commands.push(DeferredHostCommand::Minimize),
            UiAction::MaximizeWindow => self.deferred_commands.push(DeferredHostCommand::ToggleMaximize),
            UiAction::CloseWindow => self.deferred_commands.push(DeferredHostCommand::Close),
            UiAction::Navigate(route) => {
                self.model.lock().expect("model lock poisoned").route = route;
                self.show_model_picker = false;
                self.show_sampling_popover = false;
                if route == Route::Settings {
                    self.dispatch_action(UiAction::RefreshCleanupPreview);
                }
            },
            UiAction::NewChat => {
                let mut m = self.model.lock().expect("model lock poisoned");
                m.route = Route::Chat;
                m.active_chat_id = None;
                m.active_thread = None;
                self.focus = FocusTarget::Composer;
                self.thread_scroll_y = 0.0;
                if let Some(core) = self.core.lock().expect("core lock poisoned").clone()
                    && let Ok(g) = core.next_greeting(now_epoch_secs())
                {
                    m.greeting = Some(g);
                }
            },
            UiAction::CompleteWelcome => {
                self.patch_settings(serde_json::json!({ "welcomeSeen": true }));
                let mut m = self.model.lock().expect("model lock poisoned");
                m.route = Route::Chat;
                self.focus = FocusTarget::Composer;
            },
            UiAction::ToggleWelcomeAnalytics => {
                let next = {
                    let mut m = self.model.lock().expect("model lock poisoned");
                    m.welcome_analytics = !m.welcome_analytics;
                    m.welcome_analytics
                };
                self.patch_settings(serde_json::json!({ "analyticsEnabled": next }));
            },
            UiAction::SelectChat(chat_id) => {
                self.select_conversation(chat_id);
            },
            UiAction::DeleteChat(chat_id) => {
                self.delete_conversation(&chat_id);
            },
            UiAction::ToggleBirdGame => {
                self.bird_game_active = !self.bird_game_active;
                if self.bird_game_active {
                    self.bird_game.reset();
                }
            },
            UiAction::BirdFlapOrReset => {
                if self.bird_game.phase == BirdGamePhase::GameOver {
                    self.bird_game.reset();
                } else {
                    self.bird_game.flap();
                }
            },
            UiAction::FocusInput(target) => {
                self.focus = target;
            },
            UiAction::PickAttachment => self.deferred_commands.push(DeferredHostCommand::PickAttachments),
            UiAction::RemoveAttachment(hash) => {
                self.pending_attachments.retain(|(h, _)| h != &hash);
            },
            UiAction::ToggleModelPicker => {
                self.show_model_picker = !self.show_model_picker;
                self.show_sampling_popover = false;
            },
            UiAction::SelectModel(repo_id) => {
                self.show_model_picker = false;
                {
                    let mut m = self.model.lock().expect("model lock poisoned");
                    m.selected_model_repo_id = Some(repo_id.clone());
                    m.selected_effort = None;
                }
                self.patch_settings(serde_json::json!({ "defaultModelRepoId": repo_id }));
            },
            UiAction::ToggleSamplingPopover => {
                self.show_sampling_popover = !self.show_sampling_popover;
                self.show_model_picker = false;
            },
            UiAction::SelectReasoningEffort(effort) => {
                self.model.lock().expect("model lock poisoned").selected_effort = effort;
            },
            UiAction::SetSamplingGreedy(greedy) => {
                self.model.lock().expect("model lock poisoned").sampling_greedy = greedy;
            },
            UiAction::ToggleTools => {
                let mut m = self.model.lock().expect("model lock poisoned");
                m.enable_tools = !m.enable_tools;
            },
            UiAction::SendOrStop => {
                let active_run = self.model.lock().expect("model lock poisoned").active_run_id.clone();
                if let Some(run_id) = active_run {
                    if let Some(core) = self.core.lock().expect("core lock poisoned").clone() {
                        core.cancel_run(&run_id);
                    }
                } else {
                    self.send_composer_message();
                }
            },
            UiAction::SelectMessageVersion {
                message_id,
                version_index,
            } => {
                self.select_message_version(&message_id, version_index);
            },
            UiAction::RegenerateMessage(assistant_id) => {
                self.regenerate_message(assistant_id);
            },
            UiAction::ToggleReasoningExpanded(message_id) => {
                if !self.expanded_reasoning.insert(message_id.clone()) {
                    self.expanded_reasoning.remove(&message_id);
                }
            },
            UiAction::CopyCodeBlock(code) => {
                self.deferred_commands.push(DeferredHostCommand::CopyToClipboard(code));
            },
            UiAction::DownloadAction {
                repo_id,
                command,
            } => {
                self.trigger_download(repo_id, command);
            },
            UiAction::RefreshCatalog => {
                self.refresh_catalog();
            },
            UiAction::EjectModel => {
                self.eject_model();
            },
            UiAction::SetTheme(mode) => {
                let raw = match mode {
                    ThemeMode::System => "system",
                    ThemeMode::Light => "light",
                    ThemeMode::Dark => "dark",
                };
                self.patch_settings(serde_json::json!({ "theme": raw }));
            },
            UiAction::StepZoom(step) => {
                if let Some(core) = self.core.lock().expect("core lock poisoned").clone()
                    && let Ok(next) = core.step_zoom(step)
                {
                    let mut m = self.model.lock().expect("model lock poisoned");
                    m.settings.zoom = next;
                }
            },
            UiAction::ToggleAnalytics => {
                let next = !self.model.lock().expect("model lock poisoned").settings.analytics_enabled;
                self.patch_settings(serde_json::json!({ "analyticsEnabled": next }));
            },
            UiAction::ToggleAutoEject => {
                let next = !self.model.lock().expect("model lock poisoned").settings.auto_eject_enabled;
                self.patch_settings(serde_json::json!({ "autoEjectEnabled": next }));
            },
            UiAction::StepAutoEjectMinutes(delta) => {
                let next = {
                    let m = self.model.lock().expect("model lock poisoned");
                    (m.settings.auto_eject_minutes.round() as i32 + delta).clamp(1, 240)
                };
                self.patch_settings(serde_json::json!({ "autoEjectMinutes": next }));
            },
            UiAction::SaveGlobalInstructions => {
                let text = self.instructions_draft.clone();
                self.patch_settings(serde_json::json!({ "globalInstructions": text }));
            },
            UiAction::RefreshCleanupPreview => {
                self.refresh_cleanup_preview();
            },
            UiAction::ExecuteCleanup(categories) => {
                self.execute_cleanup(categories);
            },
            UiAction::ExportChatsZip => {
                if let Some(core) = self.core.lock().expect("core lock poisoned").clone()
                    && let Ok(Some(bytes)) = core.export_all_chats_zip()
                {
                    self.deferred_commands.push(DeferredHostCommand::ExportZip {
                        suggested_name: uzu_app_core::default_zip_export_filename(),
                        bytes,
                    });
                }
            },
            UiAction::ExportLogsFile => {
                if let Some(core) = self.core.lock().expect("core lock poisoned").clone()
                    && let Ok(text) = core.read_logs()
                {
                    self.deferred_commands.push(DeferredHostCommand::ExportLogs {
                        suggested_name: "uzu.log".to_string(),
                        text,
                    });
                }
            },
        }
    }

    pub fn active_reasoning_options(&self) -> Vec<(ReasoningEffort, &'static str)> {
        let Some(core) = self.core.lock().expect("core lock poisoned").clone() else {
            return Vec::new();
        };
        let repo_id = self.model.lock().expect("model lock poisoned").selected_model_repo_id.clone();
        let Some(repo_id) = repo_id else {
            return Vec::new();
        };
        let runtime = Arc::clone(&self.runtime);
        let model = runtime.block_on(async move { core.resolve_model(&repo_id).await });
        match model {
            Ok(resolved) => {
                let support = model_reasoning_support(&resolved);
                reasoning_options(&support).into_iter().map(|opt| (opt.effort, opt.label)).collect()
            },
            Err(_) => Vec::new(),
        }
    }

    fn select_conversation(
        &mut self,
        chat_id: String,
    ) {
        let Some(core) = self.core.lock().expect("core lock poisoned").clone() else {
            return;
        };
        let mut m = self.model.lock().expect("model lock poisoned");
        m.route = Route::Chat;
        m.active_chat_id = Some(chat_id.clone());
        let is_gen = m.active_run_id.is_some();
        let cat_state = if is_gen {
            CatStateId::Thinking
        } else {
            CatStateId::Idle
        };
        m.active_thread = core.chat_thread_view(&chat_id, is_gen, cat_state).ok().flatten();
        self.thread_scroll_y = 0.0;
    }

    fn delete_conversation(
        &mut self,
        chat_id: &str,
    ) {
        let Some(core) = self.core.lock().expect("core lock poisoned").clone() else {
            return;
        };
        if let Err(err) = core.delete_conversation(chat_id) {
            self.model.lock().expect("model lock poisoned").banner_message = Some(err.to_string());
            return;
        }
        let mut m = self.model.lock().expect("model lock poisoned");
        if m.active_chat_id.as_deref() == Some(chat_id) {
            m.active_chat_id = None;
            m.active_thread = None;
        }
        if let Ok(convos) = core.list_conversations() {
            m.conversations = convos;
        }
    }

    fn select_message_version(
        &self,
        message_id: &str,
        version_index: usize,
    ) {
        let Some(core) = self.core.lock().expect("core lock poisoned").clone() else {
            return;
        };
        let mut m = self.model.lock().expect("model lock poisoned");
        let Some(chat_id) = m.active_chat_id.clone() else {
            return;
        };
        if core.select_message_version(&chat_id, message_id, version_index).is_ok() {
            let is_gen = m.active_run_id.is_some();
            m.active_thread = core
                .chat_thread_view(
                    &chat_id,
                    is_gen,
                    if is_gen {
                        CatStateId::Thinking
                    } else {
                        CatStateId::Idle
                    },
                )
                .ok()
                .flatten();
        }
    }

    fn send_composer_message(&mut self) {
        let Some(core) = self.core.lock().expect("core lock poisoned").clone() else {
            return;
        };
        let text = self.composer_text.trim().to_string();
        if text.is_empty() && self.pending_attachments.is_empty() {
            return;
        }
        let attachments: Vec<String> = self.pending_attachments.drain(..).map(|(h, _)| h).collect();

        let (chat_id, model_ref, effort, greedy, enable_tools) = {
            let mut m = self.model.lock().expect("model lock poisoned");
            let Some(model_ref) = m.selected_model_repo_id.clone() else {
                m.banner_message = Some("Download and select a model first.".to_string());
                return;
            };
            let chat_id = match m.active_chat_id.clone() {
                Some(id) => id,
                None => {
                    let model_name = m
                        .catalog
                        .as_ref()
                        .and_then(|c| c.rows.iter().find(|r| r.model.repo_id == model_ref))
                        .map(|r| r.model.name.clone());
                    match core.create_conversation(None, None, Some(model_ref.clone()), model_name) {
                        Ok(created) => created.id,
                        Err(err) => {
                            m.banner_message = Some(err.to_string());
                            return;
                        },
                    }
                },
            };
            m.active_chat_id = Some(chat_id.clone());
            m.route = Route::Chat;
            (chat_id, model_ref, m.selected_effort, m.sampling_greedy, m.enable_tools)
        };

        self.composer_text.clear();
        let run_id = format!("run-{}", now_epoch_millis());
        {
            let mut m = self.model.lock().expect("model lock poisoned");
            m.active_run_id = Some(run_id.clone());
            m.live_stream = Some(LiveStreamDraft {
                chat_id: chat_id.clone(),
                run_id: run_id.clone(),
                items: Vec::new(),
                text: String::new(),
            });
            m.active_thread = core.chat_thread_view(&chat_id, true, CatStateId::Thinking).ok().flatten();
            if let Ok(convos) = core.list_conversations() {
                m.conversations = convos;
            }
        }

        let model_state = Arc::clone(&self.model);
        let hwnd_raw = self.hwnd.0 as usize;
        self.runtime.spawn(async move {
            let sampling = if greedy {
                Some(SamplingPolicyPayload::Greedy)
            } else {
                Some(SamplingPolicyPayload::Default)
            };
            let resolved_effort = match core.resolve_model(&model_ref).await {
                Ok(resolved) => resolve_requested_effort(&model_reasoning_support(&resolved), effort),
                Err(_) => effort,
            };
            let res = core
                .send_message(SendMessageRequest {
                    run_id: run_id.clone(),
                    chat_id: Some(chat_id.clone()),
                    model_ref,
                    user_text: text,
                    attachment_hashes: attachments,
                    sampling_policy: sampling,
                    reasoning_effort: resolved_effort,
                    model_chat_naming_enabled: None,
                    date_time_tool_enabled: None,
                    chart_tool_enabled: None,
                    enable_tools,
                    seed: None,
                    persist: true,
                })
                .await;
            if let Err(err) = res {
                let mut m = model_state.lock().expect("model lock poisoned");
                if m.active_run_id.as_deref() == Some(run_id.as_str()) {
                    m.active_run_id = None;
                    m.live_stream = None;
                }
                m.banner_message = Some(err.to_string());
            }
            post_wakeup_raw(hwnd_raw);
        });
    }

    fn regenerate_message(
        &mut self,
        assistant_id: Option<String>,
    ) {
        let Some(core) = self.core.lock().expect("core lock poisoned").clone() else {
            return;
        };
        let (chat_id, model_ref, effort, greedy, enable_tools) = {
            let m = self.model.lock().expect("model lock poisoned");
            let (Some(chat_id), Some(model_ref)) = (m.active_chat_id.clone(), m.selected_model_repo_id.clone()) else {
                return;
            };
            (chat_id, model_ref, m.selected_effort, m.sampling_greedy, m.enable_tools)
        };
        let run_id = format!("run-{}", now_epoch_millis());
        {
            let mut m = self.model.lock().expect("model lock poisoned");
            m.active_run_id = Some(run_id.clone());
            m.live_stream = Some(LiveStreamDraft {
                chat_id: chat_id.clone(),
                run_id: run_id.clone(),
                items: Vec::new(),
                text: String::new(),
            });
        }
        let model_state = Arc::clone(&self.model);
        let hwnd_raw = self.hwnd.0 as usize;
        self.runtime.spawn(async move {
            let sampling = if greedy {
                Some(SamplingPolicyPayload::Greedy)
            } else {
                Some(SamplingPolicyPayload::Default)
            };
            let res = core
                .regenerate_message(RegenerateRequest {
                    run_id: run_id.clone(),
                    chat_id,
                    assistant_message_id: assistant_id,
                    model_ref,
                    sampling_policy: sampling,
                    reasoning_effort: effort,
                    model_chat_naming_enabled: None,
                    date_time_tool_enabled: None,
                    chart_tool_enabled: None,
                    enable_tools,
                    seed: None,
                })
                .await;
            if let Err(err) = res {
                let mut m = model_state.lock().expect("model lock poisoned");
                if m.active_run_id.as_deref() == Some(run_id.as_str()) {
                    m.active_run_id = None;
                    m.live_stream = None;
                }
                m.banner_message = Some(err.to_string());
            }
            post_wakeup_raw(hwnd_raw);
        });
    }

    fn trigger_download(
        &self,
        repo_id: String,
        command: DownloadCommand,
    ) {
        let Some(core) = self.core.lock().expect("core lock poisoned").clone() else {
            return;
        };
        let model_state = Arc::clone(&self.model);
        let hwnd_raw = self.hwnd.0 as usize;
        self.runtime.spawn(async move {
            if let Err(err) = core.download_command(&repo_id, command).await {
                model_state.lock().expect("model lock poisoned").banner_message = Some(err.to_string());
            }
            if let Ok(catalog) = core.catalog_view(uzu_app_core::ModelScope::Chat).await {
                model_state.lock().expect("model lock poisoned").catalog = Some(catalog);
            }
            post_wakeup_raw(hwnd_raw);
        });
    }

    fn refresh_catalog(&self) {
        let Some(core) = self.core.lock().expect("core lock poisoned").clone() else {
            return;
        };
        let model_state = Arc::clone(&self.model);
        let hwnd_raw = self.hwnd.0 as usize;
        self.runtime.spawn(async move {
            if let Err(err) = core.refresh_catalog().await {
                model_state.lock().expect("model lock poisoned").banner_message = Some(err.to_string());
            }
            if let Ok(catalog) = core.catalog_view(uzu_app_core::ModelScope::Chat).await {
                model_state.lock().expect("model lock poisoned").catalog = Some(catalog);
            }
            post_wakeup_raw(hwnd_raw);
        });
    }

    fn eject_model(&self) {
        let Some(core) = self.core.lock().expect("core lock poisoned").clone() else {
            return;
        };
        let model_state = Arc::clone(&self.model);
        let hwnd_raw = self.hwnd.0 as usize;
        self.runtime.spawn(async move {
            let _ = core.eject_model().await;
            if let Ok(footer) = core.footer_view_model(false).await {
                model_state.lock().expect("model lock poisoned").footer = Some(footer);
            }
            post_wakeup_raw(hwnd_raw);
        });
    }

    fn record_bird_score(
        &self,
        score: u32,
    ) {
        let Some(core) = self.core.lock().expect("core lock poisoned").clone() else {
            return;
        };
        if let Ok(best) = core.record_bird_score(score) {
            self.model.lock().expect("model lock poisoned").bird_best_score = best;
        }
    }

    fn refresh_cleanup_preview(&self) {
        let Some(core) = self.core.lock().expect("core lock poisoned").clone() else {
            return;
        };
        let model_state = Arc::clone(&self.model);
        let hwnd_raw = self.hwnd.0 as usize;
        self.runtime.spawn(async move {
            let preview = core.cleanup_preview(&[]).await;
            model_state.lock().expect("model lock poisoned").cleanup_preview = Some(preview);
            post_wakeup_raw(hwnd_raw);
        });
    }

    fn execute_cleanup(
        &self,
        categories: Vec<CleanupCategory>,
    ) {
        let Some(core) = self.core.lock().expect("core lock poisoned").clone() else {
            return;
        };
        let model_state = Arc::clone(&self.model);
        let hwnd_raw = self.hwnd.0 as usize;
        self.runtime.spawn(async move {
            if let Err(err) = core.cleanup_execute(&categories, &[]).await {
                model_state.lock().expect("model lock poisoned").banner_message = Some(err.to_string());
            }
            let preview = core.cleanup_preview(&[]).await;
            let mut m = model_state.lock().expect("model lock poisoned");
            m.cleanup_preview = Some(preview);
            if let Ok(convos) = core.list_conversations() {
                m.conversations = convos;
            }
            post_wakeup_raw(hwnd_raw);
        });
    }

    fn patch_settings(
        &mut self,
        patch_value: serde_json::Value,
    ) {
        let Some(obj) = patch_value.as_object().cloned() else {
            return;
        };
        let Some(core) = self.core.lock().expect("core lock poisoned").clone() else {
            return;
        };
        if core.patch_settings_json(obj).is_ok() {
            let sys_dark = self.model.lock().expect("model lock poisoned").system_dark;
            if let Ok(vm) = core.settings_view_model(sys_dark) {
                let is_dark = vm.palette.is_dark;
                let mut m = self.model.lock().expect("model lock poisoned");
                m.palette = vm.palette;
                m.settings = vm;
                drop(m);
                self.deferred_commands.push(DeferredHostCommand::ApplyWindowTheme(is_dark));
            }
        }
    }
}

async fn reload_snapshot(
    core: &Arc<AppCore>,
    model: &Arc<Mutex<SharedUiModel>>,
    system_dark: bool,
) {
    let settings = core.load_settings().unwrap_or_default();
    let vm = SettingsViewModel::from_settings(&settings, system_dark);
    let conversations = core.list_conversations().unwrap_or_default();
    let catalog = core.catalog_view(uzu_app_core::ModelScope::Chat).await.ok();
    let footer = core.footer_view_model(false).await.ok();
    let greeting = core.next_greeting(now_epoch_secs()).ok();

    let mut m = model.lock().expect("model lock poisoned");
    m.is_ready = true;
    m.route = if settings.welcome_seen {
        Route::Chat
    } else {
        Route::Welcome
    };
    m.welcome_analytics = settings.analytics_enabled;
    m.bird_best_score = settings.bird_best_score;
    m.palette = vm.palette;
    m.settings = vm;
    m.conversations = conversations;
    m.selected_model_repo_id = settings
        .default_model_repo_id
        .or_else(|| {
            catalog.as_ref().and_then(|c| c.rows.iter().find(|r| r.model.is_ready)).map(|r| r.model.repo_id.clone())
        })
        .or_else(|| catalog.as_ref().and_then(|c| c.rows.first()).map(|r| r.model.repo_id.clone()));
    m.catalog = catalog;
    m.footer = footer;
    m.greeting = greeting;
}

async fn handle_core_event(
    core: &Arc<AppCore>,
    model: &Arc<Mutex<SharedUiModel>>,
    event: AppEvent,
) {
    match event {
        AppEvent::CatalogUpdated | AppEvent::DownloadUpdated(_) | AppEvent::RuntimeSessionUpdated(_) => {
            let catalog = core.catalog_view(uzu_app_core::ModelScope::Chat).await.ok();
            let footer = core.footer_view_model(false).await.ok();
            let mut m = model.lock().expect("model lock poisoned");
            if let Some(catalog) = catalog {
                if m.selected_model_repo_id.is_none() {
                    m.selected_model_repo_id = catalog
                        .rows
                        .iter()
                        .find(|r| r.model.is_ready)
                        .or_else(|| catalog.rows.first())
                        .map(|r| r.model.repo_id.clone());
                }
                m.catalog = Some(catalog);
            }
            m.footer = footer;
        },
        AppEvent::StreamDelta {
            chat_id,
            run_id,
            delta,
            ..
        } => {
            let mut m = model.lock().expect("model lock poisoned");
            if let Some(live) = &mut m.live_stream
                && live.run_id == run_id
            {
                live.text.push_str(&delta);
            } else {
                m.live_stream = Some(LiveStreamDraft {
                    chat_id,
                    run_id,
                    items: Vec::new(),
                    text: delta,
                });
            }
        },
        AppEvent::StreamTranscript {
            chat_id,
            run_id,
            items,
        } => {
            let mut m = model.lock().expect("model lock poisoned");
            if let Some(live) = &mut m.live_stream
                && live.run_id == run_id
            {
                live.items = items;
            } else {
                m.live_stream = Some(LiveStreamDraft {
                    chat_id,
                    run_id,
                    items,
                    text: String::new(),
                });
            }
        },
        AppEvent::StreamChatName {
            ..
        }
        | AppEvent::ConversationsUpdated
        | AppEvent::ConversationUpdated {
            ..
        } => {
            let convos = core.list_conversations().unwrap_or_default();
            let mut m = model.lock().expect("model lock poisoned");
            m.conversations = convos;
            if let Some(chat_id) = m.active_chat_id.clone() {
                let is_gen = m.active_run_id.is_some();
                m.active_thread = core
                    .chat_thread_view(
                        &chat_id,
                        is_gen,
                        if is_gen {
                            CatStateId::Thinking
                        } else {
                            CatStateId::Idle
                        },
                    )
                    .ok()
                    .flatten();
            }
        },
        AppEvent::StreamFinished {
            chat_id,
            run_id,
            ..
        } => {
            let convos = core.list_conversations().unwrap_or_default();
            let thread = core.chat_thread_view(&chat_id, false, CatStateId::Done).ok().flatten();
            let footer = core.footer_view_model(false).await.ok();
            let mut m = model.lock().expect("model lock poisoned");
            if m.active_run_id.as_deref() == Some(run_id.as_str()) {
                m.active_run_id = None;
                m.live_stream = None;
            }
            m.conversations = convos;
            if m.active_chat_id.as_deref() == Some(chat_id.as_str()) {
                m.active_thread = thread;
            }
            m.footer = footer;
        },
        AppEvent::StreamFailed {
            chat_id,
            run_id,
            error,
        } => {
            let thread = core.chat_thread_view(&chat_id, false, CatStateId::Grumpy).ok().flatten();
            let mut m = model.lock().expect("model lock poisoned");
            if m.active_run_id.as_deref() == Some(run_id.as_str()) {
                m.active_run_id = None;
                m.live_stream = None;
            }
            m.banner_message = Some(error);
            if m.active_chat_id.as_deref() == Some(chat_id.as_str()) {
                m.active_thread = thread;
            }
        },
        AppEvent::SettingsUpdated
        | AppEvent::ZoomUpdated {
            ..
        } => {
            let sys_dark = model.lock().expect("model lock poisoned").system_dark;
            if let Ok(vm) = core.settings_view_model(sys_dark) {
                let mut m = model.lock().expect("model lock poisoned");
                m.palette = vm.palette;
                m.settings = vm;
            }
        },
        AppEvent::StorageChanged => {
            let catalog = core.catalog_view(uzu_app_core::ModelScope::Chat).await.ok();
            let convos = core.list_conversations().unwrap_or_default();
            let mut m = model.lock().expect("model lock poisoned");
            if let Some(catalog) = catalog {
                m.catalog = Some(catalog);
            }
            m.conversations = convos;
        },
    }
}

fn post_wakeup_to(hwnd: HWND) {
    unsafe {
        let _ = PostMessageW(Some(hwnd), WM_APP_WAKEUP, WPARAM(0), LPARAM(0));
    }
}

fn post_wakeup_raw(hwnd_raw: usize) {
    let hwnd = HWND(hwnd_raw as *mut core::ffi::c_void);
    post_wakeup_to(hwnd);
}

fn now_epoch_secs() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(1)
}

fn now_epoch_millis() -> u128 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_millis()).unwrap_or(1)
}
