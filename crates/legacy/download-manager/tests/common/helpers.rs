use std::{path::Path, time::Duration};

use download_manager::{DestinationLock, DownloadState, DownloadTask, DownloadTaskRequest, LockOwner};
use kiban::stream::BoxStream;
use mock_registry::MockFiles;
use tokio::time::timeout;
use tokio_stream::StreamExt;
use uuid::Uuid;

pub fn file_request(
    source_url: &str,
    destination: &Path,
    expected_bytes: Option<u64>,
) -> DownloadTaskRequest {
    DownloadTaskRequest::file()
        .destination(destination)
        .source_url(source_url)
        .maybe_expected_bytes(expected_bytes)
        .build()
}

pub fn model_request(
    mock: &MockFiles,
    directory: &Path,
) -> DownloadTaskRequest {
    let mut files = Vec::new();
    for served in mock.files.iter() {
        files.push(
            DownloadTaskRequest::file()
                .destination(&served.name)
                .source_url(&served.url)
                .expected_bytes(served.size)
                .build(),
        );
    }
    DownloadTaskRequest::group().destination(directory).subrequests(files).build()
}

pub async fn wait_for_state(
    task: &DownloadTask,
    progress: &mut BoxStream<'static, DownloadState>,
    mut is_expected: impl FnMut(&DownloadState) -> bool,
) -> DownloadState {
    timeout(Duration::from_secs(30), async {
        let state = task.state();
        if is_expected(&state) {
            return state;
        }
        while let Some(state) = progress.next().await {
            if is_expected(&state) {
                return state;
            }
        }
        panic!("progress stream ended before the expected state");
    })
    .await
    .expect("timed out waiting for download state")
}

/// Leaves a partial download of `destination` behind, as the universal backend keeps one: the
/// bytes it wrote, and a record of how many of them it had flushed to disk.
pub async fn leave_partial(
    destination: &Path,
    written: &[u8],
    flushed: Option<usize>,
) {
    let artifact = mock_registry::artifact_path(destination, "part");
    tokio::fs::write(&artifact, written).await.expect("partial file");
    if let Some(flushed) = flushed {
        tokio::fs::write(mock_registry::artifact_path(&artifact, "synced"), flushed.to_string())
            .await
            .expect("flush record");
    }
}

pub async fn foreign_lock(destination: &Path) -> DestinationLock {
    let owner = LockOwner {
        manager_id: "foreign-manager".to_string(),
        instance_id: Uuid::new_v4(),
    };
    DestinationLock::acquire(destination, &owner).await.expect("foreign lock")
}
