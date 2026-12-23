use std::{
    collections::HashMap,
    net::SocketAddr,
    sync::{Arc, Mutex, PoisonError},
    time::Duration,
};

use http::{Method, StatusCode};
use tokio::{
    io::AsyncWriteExt,
    net::{TcpListener, TcpStream},
    task::JoinHandle as TokioJoinHandle,
    time::{MissedTickBehavior, interval},
};

use crate::{
    Behavior, Request, Result,
    request::read_request,
    response::{document_response, file_response, write_response_headers},
};

const THROTTLED_CHUNK_SIZE: usize = 64 * 1024;
const THROTTLED_CHUNK_INTERVAL: Duration = Duration::from_millis(5);

#[derive(Clone)]
pub(crate) enum Route {
    /// Answers `GET` and `HEAD` with byte ranges, subject to the server's [`Behavior`].
    File {
        bytes: Arc<[u8]>,
    },
    /// Answers any method with a fixed body once `delay` has passed.
    Document {
        status: StatusCode,
        body: Arc<[u8]>,
        delay: Duration,
    },
}

#[derive(Default)]
struct State {
    routes: HashMap<String, Route>,
    behavior: Behavior,
    requests: Vec<Request>,
}

/// An HTTP server on a loopback port whose routes can change while it runs.
/// Dropping it closes the port, so later connections are refused.
pub(crate) struct Server {
    pub(crate) url: String,
    state: Arc<Mutex<State>>,
    task: TokioJoinHandle<()>,
}

impl Server {
    pub(crate) async fn start(behavior: Behavior) -> Result<Self> {
        let listener = TcpListener::bind(("127.0.0.1", 0)).await?;
        let url = match listener.local_addr()? {
            SocketAddr::V4(address) => format!("http://{address}"),
            SocketAddr::V6(address) => format!("http://[{}]:{}", address.ip(), address.port()),
        };
        let state = Arc::new(Mutex::new(State {
            behavior,
            ..State::default()
        }));
        let task = tokio::spawn(serve(listener, state.clone()));
        Ok(Self {
            url,
            state,
            task,
        })
    }

    pub(crate) fn route(
        &self,
        path: &str,
        route: Route,
    ) {
        self.state().routes.insert(path.to_string(), route);
    }

    pub(crate) fn set_behavior(
        &self,
        behavior: Behavior,
    ) {
        self.state().behavior = behavior;
    }

    pub(crate) fn requests(&self) -> Vec<Request> {
        self.state().requests.clone()
    }

    fn state(&self) -> std::sync::MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        self.task.abort();
    }
}

async fn serve(
    listener: TcpListener,
    state: Arc<Mutex<State>>,
) {
    loop {
        let Ok((stream, _address)) = listener.accept().await else {
            break;
        };
        let state = state.clone();
        tokio::spawn(async move {
            if let Err(error) = handle(stream, state).await {
                tracing::debug!("mock server request failed: {}", error);
            }
        });
    }
}

async fn handle(
    mut stream: TcpStream,
    state: Arc<Mutex<State>>,
) -> Result<()> {
    let request = read_request(&mut stream).await?;
    let (route, behavior) = {
        let mut state = state.lock().unwrap_or_else(PoisonError::into_inner);
        state.requests.push(request.clone());
        let route = request
            .query
            .as_deref()
            .and_then(|query| state.routes.get(&format!("{}?{query}", request.path)))
            .or_else(|| state.routes.get(&request.path))
            .cloned();
        (route, state.behavior)
    };
    match route {
        None => write_response_headers(&mut stream, &document_response(StatusCode::NOT_FOUND, 0)?).await,
        Some(Route::Document {
            status,
            body,
            delay,
        }) => {
            tokio::time::sleep(delay).await;
            write_response_headers(&mut stream, &document_response(status, body.len())?).await?;
            stream.write_all(&body).await?;
            Ok(())
        },
        Some(Route::File {
            bytes,
        }) => serve_file(&mut stream, &request, bytes, behavior).await,
    }
}

async fn serve_file(
    stream: &mut TcpStream,
    request: &Request,
    bytes: Arc<[u8]>,
    behavior: Behavior,
) -> Result<()> {
    if request.method != Method::GET && request.method != Method::HEAD {
        return write_response_headers(stream, &document_response(StatusCode::METHOD_NOT_ALLOWED, 0)?).await;
    }
    let bytes = if behavior.contains(Behavior::CORRUPT_BODY) {
        corrupt_bytes(&bytes)
    } else {
        bytes
    };
    let bytes = if behavior.contains(Behavior::TRUNCATE_BODY) {
        truncate_bytes(&bytes)
    } else {
        bytes
    };
    let file_size = bytes.len() as u64;
    let (status, body_start, body_end_exclusive) =
        parse_range(request.range.as_deref(), file_size).unwrap_or((StatusCode::OK, 0, file_size));
    let response = file_response(status, body_start, body_end_exclusive, file_size)?;

    write_response_headers(stream, &response).await?;
    if request.method == Method::GET && response.status() != StatusCode::RANGE_NOT_SATISFIABLE {
        write_file_body(stream, &bytes[body_start as usize..body_end_exclusive as usize], behavior).await?;
    }
    Ok(())
}

async fn write_file_body(
    stream: &mut TcpStream,
    body: &[u8],
    behavior: Behavior,
) -> Result<()> {
    if !behavior.contains(Behavior::THROTTLED) {
        stream.write_all(body).await?;
        return Ok(());
    }

    let mut throttle = interval(THROTTLED_CHUNK_INTERVAL);
    throttle.set_missed_tick_behavior(MissedTickBehavior::Delay);
    for chunk in body.chunks(THROTTLED_CHUNK_SIZE) {
        throttle.tick().await;
        stream.write_all(chunk).await?;
        stream.flush().await?;
    }
    Ok(())
}

fn corrupt_bytes(bytes: &Arc<[u8]>) -> Arc<[u8]> {
    let mut corrupted_bytes = bytes.to_vec();
    if let Some(first_byte) = corrupted_bytes.first_mut() {
        *first_byte = first_byte.wrapping_add(1);
    }
    corrupted_bytes.into()
}

fn truncate_bytes(bytes: &Arc<[u8]>) -> Arc<[u8]> {
    if bytes.is_empty() {
        return bytes.clone();
    }
    bytes[..bytes.len() - 1].to_vec().into()
}

fn parse_range(
    header: Option<&str>,
    file_size: u64,
) -> Option<(StatusCode, u64, u64)> {
    let range = header?.strip_prefix("bytes=")?;
    let (start, end) = range.split_once('-')?;
    let start = start.parse::<u64>().ok()?;
    if start >= file_size {
        return Some((StatusCode::RANGE_NOT_SATISFIABLE, 0, 0));
    }
    let end_exclusive = end.parse::<u64>().ok().map_or(file_size, |end| (end + 1).min(file_size));
    Some((StatusCode::PARTIAL_CONTENT, start, end_exclusive))
}
