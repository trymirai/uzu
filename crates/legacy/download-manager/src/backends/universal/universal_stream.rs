use std::{sync::Arc, time::Duration};

use futures_util::StreamExt;
use kiban::{fs, fs::PartFile, time::Instant};
use reqwest::{
    Client, StatusCode,
    header::{AUTHORIZATION, CONTENT_LENGTH, CONTENT_RANGE, RANGE},
};
use tokio::sync::{oneshot::Sender as TokioOneshotSender, watch::Receiver as TokioWatchReceiver};

use crate::{
    backends::{
        BackendEvent, BackendEventSender, DownloadGeneration,
        universal::{ContentRange, UniversalBackendError, resume_point},
    },
    file_download::DownloadConfig,
};

const RETRIES: u16 = 3;
const RETRY_DELAY: Duration = Duration::from_millis(250);
const PROGRESS_INTERVAL: Duration = Duration::from_millis(500);
/// A transfer that ends without warning, as when the process is killed, loses at most this much.
const CHECKPOINT_INTERVAL: Duration = Duration::from_secs(5);

pub struct UniversalStream {
    client: Client,
    config: Arc<DownloadConfig>,
    generation: DownloadGeneration,
    events: BackendEventSender,
    pause: TokioWatchReceiver<bool>,
    completion: TokioOneshotSender<()>,
}

impl UniversalStream {
    pub fn new(
        config: Arc<DownloadConfig>,
        generation: DownloadGeneration,
        events: BackendEventSender,
        pause: TokioWatchReceiver<bool>,
        completion: TokioOneshotSender<()>,
    ) -> Self {
        Self {
            client: Self::client(),
            config,
            generation,
            events,
            pause,
            completion,
        }
    }

    fn client() -> Client {
        #[cfg(not(target_family = "wasm"))]
        {
            Client::builder()
                .http2_adaptive_window(true)
                .build()
                .expect("the HTTP client is built from constant settings")
        }
        // The browser manages the connection itself.
        #[cfg(target_family = "wasm")]
        Client::new()
    }

    pub async fn run(mut self) {
        let mut attempt = 0_u16;
        let outcome = loop {
            match self.attempt().await {
                Err(error @ (UniversalBackendError::Http(_) | UniversalBackendError::Io(_))) if attempt < RETRIES => {
                    attempt += 1;
                    tracing::debug!(%error, attempt, "retrying universal download");
                    kiban::time::sleep(RETRY_DELAY).await;
                },
                outcome => break outcome,
            }
        };
        match outcome {
            Ok(true) => {},
            Ok(false) => {
                self.events
                    .send_terminal(BackendEvent::Completed {
                        generation: self.generation,
                    })
                    .await
            },
            Err(error) => {
                self.events
                    .send_terminal(BackendEvent::Error {
                        generation: self.generation,
                        message: error.to_string(),
                    })
                    .await
            },
        }
        let _ = self.completion.send(());
    }

    /// Fetches what the partial file lacks and completes the destination. `true` means paused.
    async fn attempt(&mut self) -> Result<bool, UniversalBackendError> {
        let config = &self.config;
        let artifact = config.resume_artifact_path.as_path();
        let mut resume_from = resume_point::read(artifact).await;
        let mut request = self.client.get(&config.source_url);
        if let Some(token) = &config.bearer_token {
            request = request.header(AUTHORIZATION, token.header_value());
        }
        if resume_from > 0 {
            request = request.header(RANGE, format!("bytes={resume_from}-"));
        }
        let response = tokio::select! {
            _ = Self::paused(&mut self.pause) => return Ok(true),
            response = request.send() => response?,
        };
        let status = response.status();
        if resume_from > 0 {
            match status {
                StatusCode::PARTIAL_CONTENT => {
                    let range = ContentRange::parse(response.headers().get(CONTENT_RANGE))?;
                    if range.start != Some(resume_from) {
                        return Err(UniversalBackendError::Protocol(format!(
                            "server returned bytes starting at {} but client requested {resume_from}",
                            range.start.unwrap_or(0)
                        )));
                    }
                },
                StatusCode::OK => {
                    // Some servers (notably ModelScope for non-LFS files) honor Range with 200 OK
                    // and a Content-Range header instead of 206 Partial Content.
                    if let Some(header) = response.headers().get(CONTENT_RANGE) {
                        let range = ContentRange::parse(Some(header))?;
                        if range.start != Some(resume_from) {
                            return Err(UniversalBackendError::Protocol(format!(
                                "server returned bytes starting at {} but client requested {resume_from}",
                                range.start.unwrap_or(0)
                            )));
                        }
                    } else {
                        resume_from = 0;
                    }
                },
                StatusCode::RANGE_NOT_SATISFIABLE => {
                    let total =
                        ContentRange::parse(response.headers().get(CONTENT_RANGE)).ok().and_then(|range| range.total);
                    if total == Some(resume_from) {
                        self.events.send_progress(self.generation, resume_from, Some(resume_from));
                        Self::complete(config).await?;
                        return Ok(false);
                    }
                    let _ = fs::asyn::remove_file(artifact).await;
                    let _ = resume_point::remove(artifact).await;
                    return Err(UniversalBackendError::Protocol(format!(
                        "server did not honor range request: status {status}"
                    )));
                },
                _ => {
                    response.error_for_status_ref()?;
                    return Err(UniversalBackendError::Protocol(format!(
                        "server did not honor range request: status {status}"
                    )));
                },
            }
        }
        let response = response.error_for_status()?;
        let total_bytes = response
            .headers()
            .get(CONTENT_LENGTH)
            .and_then(|value| value.to_str().ok())
            .and_then(|value| value.parse::<u64>().ok())
            .map(|remaining| remaining.saturating_add(resume_from));
        if let (Some(total_bytes), Some(expected_bytes)) = (total_bytes, config.expected_bytes)
            && total_bytes != expected_bytes
        {
            return Err(UniversalBackendError::Protocol(format!(
                "server offers {total_bytes} bytes for a file declared to be {expected_bytes} bytes"
            )));
        }

        if resume_from == 0 {
            resume_point::reset(artifact).await?;
        }
        let mut file = <dyn PartFile>::new(artifact, resume_from).await?;
        let mut downloaded_bytes = resume_from;
        let mut last_progress = Instant::now().checked_sub(PROGRESS_INTERVAL).unwrap_or_else(Instant::now);
        let mut last_checkpoint = Instant::now();
        let mut body = response.bytes_stream();
        let transfer = async {
            loop {
                let chunk = tokio::select! {
                    _ = Self::paused(&mut self.pause) => {
                        return Ok(true);
                    },
                    chunk = body.next() => chunk,
                };
                let Some(chunk) = chunk else {
                    break;
                };
                let chunk = chunk?;
                if let Some(expected_bytes) = config.expected_bytes
                    && downloaded_bytes + chunk.len() as u64 > expected_bytes
                {
                    return Err(UniversalBackendError::Protocol(format!(
                        "response exceeded the declared size of {expected_bytes} bytes"
                    )));
                }
                file.write_all(&chunk).await?;
                downloaded_bytes += chunk.len() as u64;
                if last_progress.elapsed() >= PROGRESS_INTERVAL {
                    self.events.send_progress(self.generation, downloaded_bytes, total_bytes);
                    last_progress = Instant::now();
                }
                // In the browser a flush rewrites the whole file, so it is left to the end of the transfer.
                if cfg!(not(target_family = "wasm")) && last_checkpoint.elapsed() >= CHECKPOINT_INTERVAL {
                    file.sync().await?;
                    resume_point::commit(artifact, downloaded_bytes).await?;
                    last_checkpoint = Instant::now();
                }
            }
            Ok::<_, UniversalBackendError>(false)
        }
        .await;
        // However the transfer ended, what it wrote is flushed and recorded for the next one.
        let checkpoint = async {
            file.sync().await?;
            resume_point::commit(artifact, downloaded_bytes).await
        }
        .await;
        drop(file);
        self.events.send_progress(self.generation, downloaded_bytes, total_bytes);
        let paused = transfer?;
        checkpoint?;
        if paused {
            return Ok(true);
        }
        Self::complete(config).await?;
        Ok(false)
    }

    /// Gives the partial file, which is flushed in full, the name that says it is complete.
    async fn complete(config: &DownloadConfig) -> Result<(), UniversalBackendError> {
        fs::asyn::rename(&config.resume_artifact_path, &config.destination).await?;
        let _ = resume_point::remove(&config.resume_artifact_path).await;
        Ok(())
    }

    async fn paused(pause: &mut TokioWatchReceiver<bool>) {
        if *pause.borrow() {
            return;
        }
        let _ = pause.changed().await;
    }
}
