use std::{sync::Mutex, time::Duration};

use serde::Serialize;
use serde_json::{Map, Value};
use shoji::types::session::chat::{ChatReplyJoulesPerToken, ChatReplyStats};
use tokio::{sync::mpsc, task::JoinHandle};
use uzu::{
    engine::Engine,
    registry::mirai::CatalogDevice,
    session::api::{Client, Endpoint, RetryConfig},
};

const TELEMETRY_BASE_URL: &str = "https://sdk.trymirai.com/api/v2";

#[derive(Debug, Clone, Serialize)]
#[serde(tag = "event_name", content = "payload", rename_all = "snake_case")]
pub enum TelemetryEvent {
    #[serde(rename = "model_download_started")]
    DownloadStarted {
        model_id: String,
    },
    #[serde(rename = "model_download_finished")]
    DownloadFinished {
        model_id: String,
    },
    #[serde(rename = "model_inference_started")]
    InferenceStarted {
        model_id: String,
    },
    #[serde(rename = "model_inference_finished")]
    InferenceFinished {
        model_id: String,
        stats: Box<TelemetryStats>,
    },
    #[serde(rename = "model_inference_failed")]
    InferenceFailed {
        error: &'static str,
    },
}

#[derive(Debug, Clone, Serialize)]
pub struct TelemetryStats {
    #[serde(flatten)]
    pub stats: ChatReplyStats,
    pub input_joules_per_token: Option<ChatReplyJoulesPerToken>,
    pub output_joules_per_token: Option<ChatReplyJoulesPerToken>,
}

impl From<ChatReplyStats> for TelemetryStats {
    fn from(stats: ChatReplyStats) -> Self {
        Self {
            input_joules_per_token: stats.input_joules_per_token(),
            output_joules_per_token: stats.output_joules_per_token(),
            stats,
        }
    }
}

#[derive(Serialize)]
struct Context {
    engine_session_id: String,
    app_version: &'static str,
    uzu_version: String,
    toolchain_version: String,
    device: CatalogDevice,
}

#[derive(Serialize)]
struct Record {
    event_time: String,
    #[serde(flatten)]
    event: TelemetryEvent,
}

#[derive(Serialize)]
struct Body<'a> {
    #[serde(flatten)]
    context: &'a Context,
    #[serde(flatten)]
    record: &'a Record,
}

struct EventsEndpoint;
impl Endpoint for EventsEndpoint {
    const PATH: &'static str = "telemetry/events";
    type Request = Value;
    type Response = ();
}

#[derive(Debug)]
struct Worker {
    sender: mpsc::Sender<Record>,
    task: JoinHandle<()>,
}

impl Drop for Worker {
    fn drop(&mut self) {
        self.task.abort();
    }
}

impl Worker {
    fn start() -> Option<Self> {
        let context = Context {
            engine_session_id: uuid::Uuid::new_v4().to_string(),
            app_version: env!("CARGO_PKG_VERSION"),
            uzu_version: Engine::version(),
            toolchain_version: Engine::toolchain_version(),
            device: CatalogDevice::current(),
        };
        let client = Client::builder()
            .base_url(TELEMETRY_BASE_URL)
            .retry(RetryConfig {
                max_attempts: 2,
                base_delay: Duration::from_secs(1),
                budget: Duration::from_secs(10),
            })
            .build()
            .ok()?;
        let (sender, mut receiver) = mpsc::channel::<Record>(64);
        let task = tokio::spawn(async move {
            while let Some(record) = receiver.recv().await {
                let Ok(body) = serde_json::to_value(Body {
                    context: &context,
                    record: &record,
                }) else {
                    continue;
                };
                let _ = client.send::<EventsEndpoint>(&body).await;
            }
        });
        Some(Self {
            sender,
            task,
        })
    }
}

#[derive(Debug, Default)]
pub struct TelemetryClient {
    worker: Mutex<Option<Worker>>,
}

impl TelemetryClient {
    pub fn apply_enabled(
        &self,
        enabled: bool,
    ) {
        let mut worker = self.worker.lock().expect("telemetry mutex poisoned");
        if !enabled {
            *worker = None;
        } else if worker.is_none() {
            *worker = Worker::start();
        }
    }

    pub fn report(
        &self,
        build: impl FnOnce() -> TelemetryEvent,
    ) {
        if let Some(worker) = self.worker.lock().expect("telemetry mutex poisoned").as_ref() {
            let _ = worker.sender.try_send(Record {
                event_time: jiff::Timestamp::now().strftime("%Y-%m-%dT%H:%M:%SZ").to_string(),
                event: build(),
            });
        }
    }
}

pub fn analytics_enabled_from_json(settings: &Map<String, Value>) -> bool {
    settings.get("analyticsEnabled").and_then(Value::as_bool) == Some(true)
}

#[cfg(test)]
mod tests {
    use std::{sync::Mutex, time::Duration};

    use tokio::sync::mpsc;

    use crate::telemetry::{TelemetryClient, TelemetryEvent, Worker, analytics_enabled_from_json};

    #[test]
    fn telemetry_requires_explicit_opt_in() {
        let off = TelemetryClient::default();
        off.report(|| panic!("must never evaluate event builder when opted out"));
        assert!(!analytics_enabled_from_json(serde_json::json!({}).as_object().unwrap()));
        assert!(!analytics_enabled_from_json(serde_json::json!({"analyticsEnabled": "true"}).as_object().unwrap()));
        assert!(analytics_enabled_from_json(serde_json::json!({"analyticsEnabled": true}).as_object().unwrap()));
    }

    #[tokio::test]
    async fn opting_out_aborts_worker_immediately() {
        let (sender, receiver) = mpsc::channel(4);
        let (started, ready) = tokio::sync::oneshot::channel();
        let task = tokio::spawn(async move {
            let _rx = receiver;
            let _ = started.send(());
            std::future::pending::<()>().await;
        });
        let client = TelemetryClient {
            worker: Mutex::new(Some(Worker {
                sender: sender.clone(),
                task,
            })),
        };
        ready.await.unwrap();
        client.report(|| TelemetryEvent::DownloadStarted {
            model_id: "m".into(),
        });
        assert_eq!(sender.capacity(), 3);
        client.apply_enabled(false);
        tokio::time::timeout(Duration::from_secs(1), sender.closed()).await.unwrap();
        client.report(|| panic!("must stop collecting once disabled"));
    }
}
