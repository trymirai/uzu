use std::{
    fs::{self, OpenOptions},
    io::{self, Write},
    path::{Path, PathBuf},
};

use tracing::Dispatch;
use tracing_appender::non_blocking::WorkerGuard;
use tracing_subscriber::EnvFilter;

const MAX_LOG_SIZE_BYTES: u64 = 50 * 1024 * 1024;

struct FileWriter(PathBuf);

impl Write for FileWriter {
    fn write(
        &mut self,
        bytes: &[u8],
    ) -> io::Result<usize> {
        if fs::metadata(&self.0).is_ok_and(|metadata| metadata.len() >= MAX_LOG_SIZE_BYTES) {
            fs::rename(&self.0, self.0.with_extension("log.1"))?;
        }
        OpenOptions::new().append(true).create(true).open(&self.0)?.write(bytes)
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// A file subscriber for applications. Attach the dispatch to a future with
/// `WithSubscriber::with_subscriber` and retain the guard until that work finishes.
pub fn file(directory: &Path) -> io::Result<(Dispatch, WorkerGuard)> {
    let filter =
        EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info,download_manager=debug,uzu=debug"));
    file_with_filter(directory, filter)
}

fn file_with_filter(
    directory: &Path,
    filter: EnvFilter,
) -> io::Result<(Dispatch, WorkerGuard)> {
    fs::create_dir_all(directory)?;
    let (writer, guard) = tracing_appender::non_blocking(FileWriter(directory.join("mirai.log")));
    let subscriber = tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_writer(writer)
        .with_ansi(false)
        .with_thread_ids(true)
        .with_line_number(true)
        .finish();
    Ok((Dispatch::new(subscriber), guard))
}

#[cfg(test)]
mod tests {
    use tracing::instrument::WithSubscriber;

    use super::*;

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn scoped_file_log_follows_engine_tasks_and_flushes_on_drop() {
        let directory = tempfile::tempdir().unwrap();
        let (dispatch, guard) = file_with_filter(directory.path(), EnvFilter::new("info")).unwrap();
        tracing::info!("outside the file subscriber");
        async {
            let (finished, ready) = tokio::sync::oneshot::channel();
            kiban::rt::spawn(async move {
                tracing::info!("inside the engine task");
                finished.send(()).unwrap();
            });
            ready.await.unwrap();
        }
        .with_subscriber(dispatch)
        .await;
        drop(guard);
        let log = fs::read_to_string(directory.path().join("mirai.log")).unwrap();
        assert!(log.contains("inside the engine task"));
        assert!(!log.contains("outside the file subscriber"));
    }
}
