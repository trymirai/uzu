use std::{
    collections::HashMap,
    sync::{Arc, Mutex},
    time::Duration,
};

use nagare::{
    chat::{ChatInstance, ChatSession},
    tool::func_def::ToolDescriptor,
};
use shoji::types::{
    basic::{CancelToken, SamplingParameters, SamplingSeed},
    model::Model,
    session::chat::ChatConfig,
};
use tokio::{sync::Mutex as AsyncMutex, task::JoinHandle};
use uzu::{
    engine::{Engine, ReasoningSupport},
    storage::DownloadPhase,
};

use crate::{
    catalog::primary_repo_id,
    error::{AppCoreError, AppCoreResult},
    events::{AppEvent, EventBus, RuntimeSessionSnapshot},
    logging::AppLogger,
    reasoning::model_reasoning_support,
    tools::{ChatNaming, builtin_tool_descriptors, resolve_tool_enabled},
};

#[derive(Default)]
struct RunCancel {
    requested: bool,
    token: Option<CancelToken>,
}

pub struct ResidentSession {
    pub repo_id: String,
    pub identifier: String,
    pub model_name: String,
    pub session: ChatSession,
    pub instance: ChatInstance,
    pub model_chat_naming_enabled: bool,
    pub date_time_tool_enabled: bool,
    pub chart_tool_enabled: bool,
    pub enable_tools: bool,
    pub naming: Option<ChatNaming>,
    pub support: ReasoningSupport,
}

#[derive(Debug, Clone, Copy)]
pub struct SessionToolsOptions {
    pub model_chat_naming_enabled: Option<bool>,
    pub date_time_tool_enabled: Option<bool>,
    pub chart_tool_enabled: Option<bool>,
    pub seed: Option<i64>,
    pub enable_tools: bool,
    pub global_chat_naming_enabled: Option<bool>,
}

impl Default for SessionToolsOptions {
    fn default() -> Self {
        Self {
            model_chat_naming_enabled: None,
            date_time_tool_enabled: None,
            chart_tool_enabled: None,
            seed: None,
            enable_tools: true,
            global_chat_naming_enabled: None,
        }
    }
}

pub struct ResidencyManager {
    session: AsyncMutex<Option<ResidentSession>>,
    pub run_lock: AsyncMutex<()>,
    cancels: Mutex<HashMap<String, RunCancel>>,
    idle_config: Mutex<(bool, u64)>,
    idle_timer: Mutex<Option<JoinHandle<()>>>,
}

impl Default for ResidencyManager {
    fn default() -> Self {
        Self {
            session: AsyncMutex::new(None),
            run_lock: AsyncMutex::new(()),
            cancels: Mutex::new(HashMap::new()),
            idle_config: Mutex::new((true, 15 * 60_000)),
            idle_timer: Mutex::new(None),
        }
    }
}

impl ResidencyManager {
    pub fn register_run(
        &self,
        run_id: &str,
    ) {
        self.cancels.lock().expect("cancels lock poisoned").insert(run_id.to_string(), RunCancel::default());
    }

    pub fn finish_run(
        &self,
        run_id: &str,
    ) {
        self.cancels.lock().expect("cancels lock poisoned").remove(run_id);
    }

    pub fn request_cancel(
        &self,
        run_id: &str,
    ) {
        if let Some(run) = self.cancels.lock().expect("cancels lock poisoned").get_mut(run_id) {
            run.requested = true;
            if let Some(token) = &run.token {
                token.cancel();
            }
        }
    }

    pub fn cancel_requested(
        &self,
        run_id: &str,
    ) -> bool {
        self.cancels.lock().expect("cancels lock poisoned").get(run_id).is_some_and(|r| r.requested)
    }

    pub fn attach_cancel_token(
        &self,
        run_id: &str,
        token: CancelToken,
    ) {
        if let Some(run) = self.cancels.lock().expect("cancels lock poisoned").get_mut(run_id) {
            if run.requested {
                token.cancel();
            }
            run.token = Some(token);
        }
    }

    pub fn cancel_idle_timer(&self) {
        if let Some(handle) = self.idle_timer.lock().expect("idle timer lock poisoned").take() {
            handle.abort();
        }
    }

    pub fn apply_auto_eject_config(
        self: &Arc<Self>,
        enabled: bool,
        idle_ms: u64,
        events: Arc<EventBus>,
    ) {
        *self.idle_config.lock().expect("idle config lock poisoned") = (enabled, idle_ms);
        if !enabled {
            self.cancel_idle_timer();
            return;
        }
        let Ok(_run_guard) = self.run_lock.try_lock() else {
            return;
        };
        let Ok(session) = self.session.try_lock() else {
            return;
        };
        if let Some(resident) = session.as_ref() {
            self.arm_idle_timer(&resident.repo_id, &resident.identifier, events);
        }
    }

    pub fn arm_idle_timer(
        self: &Arc<Self>,
        repo_id: &str,
        identifier: &str,
        events: Arc<EventBus>,
    ) {
        let (enabled, idle_ms) = *self.idle_config.lock().expect("idle config lock poisoned");
        self.cancel_idle_timer();
        if !enabled {
            return;
        }
        let mgr = Arc::clone(self);
        let repo_id = repo_id.to_string();
        let identifier = identifier.to_string();
        let handle = tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(idle_ms)).await;
            mgr.evict(&repo_id, &identifier, &events).await;
        });
        *self.idle_timer.lock().expect("idle timer lock poisoned") = Some(handle);
    }

    pub async fn ensure_session(
        self: &Arc<Self>,
        engine: &Engine,
        model: &Model,
        options: SessionToolsOptions,
        events: &EventBus,
        logger: &AppLogger,
    ) -> AppCoreResult<(ChatSession, ReasoningSupport, Option<ChatNaming>, bool)> {
        if !model.is_chat_capable() {
            return Err(AppCoreError::UnsupportedModelKind {
                reference: model.identifier.clone(),
                expected: "chat",
            });
        }
        if model.is_downloadable()
            && !matches!(engine.ready_download_state(model).await?.phase, DownloadPhase::Downloaded {})
        {
            return Err(AppCoreError::ModelNotDownloaded {
                reference: primary_repo_id(model),
            });
        }

        let repo_id = primary_repo_id(model);
        let model_size = model.properties.as_ref().map(|p| p.size);
        let naming_pref = options.model_chat_naming_enabled.or(options.global_chat_naming_enabled);
        let model_chat_naming_enabled = options.enable_tools && resolve_tool_enabled(naming_pref, model_size);
        let date_time_tool_enabled =
            options.enable_tools && resolve_tool_enabled(options.date_time_tool_enabled, model_size);
        let chart_tool_enabled = options.enable_tools && resolve_tool_enabled(options.chart_tool_enabled, model_size);

        let mut guard = self.session.lock().await;
        if let Some(resident) = guard.as_ref()
            && resident.identifier == model.identifier
        {
            if resident.model_chat_naming_enabled == model_chat_naming_enabled
                && resident.date_time_tool_enabled == date_time_tool_enabled
                && resident.chart_tool_enabled == chart_tool_enabled
                && resident.enable_tools == options.enable_tools
            {
                return Ok((
                    resident.session.clone(),
                    resident.support.clone(),
                    resident.naming.clone(),
                    resident.enable_tools,
                ));
            }
            let prev = guard.take().expect("resident session");
            prev.session.cancel_and_drain().await;
            drop(prev.session);
            let (session, naming) = build_session_from_instance(
                &prev.instance,
                model_chat_naming_enabled,
                date_time_tool_enabled,
                chart_tool_enabled,
            )
            .await?;
            let support = prev.support.clone();
            *guard = Some(ResidentSession {
                repo_id: prev.repo_id,
                identifier: prev.identifier,
                model_name: prev.model_name,
                session: session.clone(),
                instance: prev.instance,
                model_chat_naming_enabled,
                date_time_tool_enabled,
                chart_tool_enabled,
                enable_tools: options.enable_tools,
                naming: naming.clone(),
                support: support.clone(),
            });
            return Ok((session, support, naming, options.enable_tools));
        }

        if let Some(previous) = guard.take() {
            events.emit(AppEvent::RuntimeSessionUpdated(RuntimeSessionSnapshot {
                repo_id: previous.repo_id.clone(),
                identifier: previous.identifier.clone(),
                loading: false,
                ejecting: true,
                active: false,
            }));
            previous.session.cancel_and_drain().await;
            drop(previous);
        }

        events.emit(AppEvent::RuntimeSessionUpdated(RuntimeSessionSnapshot {
            repo_id: repo_id.clone(),
            identifier: model.identifier.clone(),
            loading: true,
            ejecting: false,
            active: false,
        }));

        let sampling_seed = match options.seed {
            Some(seed) => SamplingSeed::Custom {
                seed,
            },
            None => SamplingSeed::Default {},
        };
        let config = ChatConfig::default().with_sampling_seed(sampling_seed);
        let instance = match engine.chat_instance(model.clone(), config).await {
            Ok(instance) => instance,
            Err(err) => {
                logger.error(
                    "session:instance-failed",
                    Some(serde_json::json!({ "repoId": repo_id, "error": err.to_string() })),
                );
                events.emit(AppEvent::RuntimeSessionUpdated(RuntimeSessionSnapshot {
                    repo_id: repo_id.clone(),
                    identifier: model.identifier.clone(),
                    loading: false,
                    ejecting: false,
                    active: false,
                }));
                return Err(err.into());
            },
        };
        let (session, naming) = match build_session_from_instance(
            &instance,
            model_chat_naming_enabled,
            date_time_tool_enabled,
            chart_tool_enabled,
        )
        .await
        {
            Ok(built) => built,
            Err(err) => {
                events.emit(AppEvent::RuntimeSessionUpdated(RuntimeSessionSnapshot {
                    repo_id: repo_id.clone(),
                    identifier: model.identifier.clone(),
                    loading: false,
                    ejecting: false,
                    active: false,
                }));
                return Err(err);
            },
        };
        let support = model_reasoning_support(model);
        *guard = Some(ResidentSession {
            repo_id: repo_id.clone(),
            identifier: model.identifier.clone(),
            model_name: model.name(),
            session: session.clone(),
            instance,
            model_chat_naming_enabled,
            date_time_tool_enabled,
            chart_tool_enabled,
            enable_tools: options.enable_tools,
            naming: naming.clone(),
            support: support.clone(),
        });
        events.emit(AppEvent::RuntimeSessionUpdated(RuntimeSessionSnapshot {
            repo_id,
            identifier: model.identifier.clone(),
            loading: false,
            ejecting: false,
            active: true,
        }));
        Ok((session, support, naming, options.enable_tools))
    }

    pub async fn active_snapshot(&self) -> Option<RuntimeSessionSnapshot> {
        self.session.lock().await.as_ref().map(|resident| RuntimeSessionSnapshot {
            repo_id: resident.repo_id.clone(),
            identifier: resident.identifier.clone(),
            loading: false,
            ejecting: false,
            active: true,
        })
    }

    pub async fn active_model_ids(&self) -> Vec<String> {
        let guard = self.session.lock().await;
        match guard.as_ref() {
            Some(r) => vec![r.identifier.clone(), r.repo_id.clone()],
            None => Vec::new(),
        }
    }

    pub async fn rearm_if_resident(
        self: &Arc<Self>,
        events: Arc<EventBus>,
    ) {
        if let Some(resident) = self.session.lock().await.as_ref() {
            self.arm_idle_timer(&resident.repo_id, &resident.identifier, events);
        }
    }

    pub async fn evict(
        &self,
        repo_id: &str,
        identifier: &str,
        events: &EventBus,
    ) -> bool {
        let mut guard = self.session.lock().await;
        let Some(resident) = guard.take() else {
            return false;
        };
        let actual_repo = if repo_id.is_empty() {
            resident.repo_id.clone()
        } else {
            repo_id.to_string()
        };
        let actual_id = if identifier.is_empty() {
            resident.identifier.clone()
        } else {
            identifier.to_string()
        };
        events.emit(AppEvent::RuntimeSessionUpdated(RuntimeSessionSnapshot {
            repo_id: actual_repo.clone(),
            identifier: actual_id.clone(),
            loading: false,
            ejecting: true,
            active: false,
        }));
        resident.session.cancel_and_drain().await;
        drop(resident);
        events.emit(AppEvent::RuntimeSessionUpdated(RuntimeSessionSnapshot {
            repo_id: actual_repo,
            identifier: actual_id,
            loading: false,
            ejecting: false,
            active: false,
        }));
        true
    }

    pub async fn evict_any(
        &self,
        events: &EventBus,
    ) -> bool {
        self.cancel_idle_timer();
        self.evict("", "", events).await
    }

    pub async fn active_sampling_defaults(&self) -> Option<SamplingParameters> {
        let guard = self.session.lock().await;
        let resident = guard.as_ref()?;
        resident.session.sampling_defaults().await
    }
}

async fn build_session_from_instance(
    instance: &ChatInstance,
    model_chat_naming_enabled: bool,
    date_time_tool_enabled: bool,
    chart_tool_enabled: bool,
) -> AppCoreResult<(ChatSession, Option<ChatNaming>)> {
    let mut session = ChatSession::with_instance(instance).await?;
    let naming = if model_chat_naming_enabled && session.supports_tool_calls().await {
        Some(ChatNaming::default())
    } else {
        None
    };
    let descriptors: Vec<ToolDescriptor> =
        builtin_tool_descriptors(naming.as_ref(), date_time_tool_enabled, chart_tool_enabled);
    if !descriptors.is_empty() && session.supports_tool_calls().await {
        session.add_tools(descriptors).await?;
    }
    Ok((session, naming))
}
