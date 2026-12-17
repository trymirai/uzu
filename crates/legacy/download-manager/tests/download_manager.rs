mod common;

use std::{path::Path, sync::Arc, time::Duration};

use download_manager::{
    DestinationLock, DownloadError, DownloadManager, DownloadManagerType, DownloadPhase, DownloadState, DownloadTask,
    DownloadTaskRequest, LockError, LockOwner,
};
use kiban::rt::RuntimeHandle;
use rstest::rstest;
use tokio::time::timeout;
use uuid::Uuid;
use wiremock::{
    Mock, MockServer, ResponseTemplate,
    matchers::{header, method, path},
};

use crate::common::{
    Behavior, MockFiles, artifact_path, file_request, foreign_lock, leave_partial, model_request, wait_for_state,
};

const HELLO: &[u8] = b"hello\n";

fn manager(kind: DownloadManagerType) -> DownloadManager {
    DownloadManager::new(kind, RuntimeHandle::current())
}

fn assert_sequential(
    task: &DownloadTask,
    state: &DownloadState,
    last_downloaded_bytes: &mut i64,
) {
    let downloading =
        task.subtasks().iter().filter(|child| matches!(child.state().phase, DownloadPhase::Downloading {})).count();
    assert!(downloading <= 1, "{downloading} files downloading at once");
    assert!(state.downloaded_bytes >= *last_downloaded_bytes, "downloaded bytes went backwards");
    *last_downloaded_bytes = state.downloaded_bytes;
}

#[rstest]
#[case::universal(DownloadManagerType::Universal)]
#[cfg_attr(target_vendor = "apple", case::native(DownloadManagerType::Native))]
#[tokio::test(flavor = "multi_thread")]
async fn model_lifecycle(#[case] kind: DownloadManagerType) -> Result<(), Box<dyn std::error::Error>> {
    let mock = MockFiles::start_with(Behavior::THROTTLED).await?;
    let directory = tempfile::tempdir()?;
    let manager = manager(kind);
    let request = model_request(&mock, directory.path());
    let total_bytes = mock.files.iter().map(|served| served.size as i64).sum::<i64>();
    let mut last_downloaded_bytes = 0;

    let model = manager.download_task(request.clone()).await?;
    assert!(Arc::ptr_eq(&model, &manager.download_task(request.clone()).await?));
    let bundle_request = DownloadTaskRequest::group()
        .destination(directory.path().join("bundle"))
        .subrequests(vec![request.clone()])
        .build();
    let bundle = manager.download_task(bundle_request).await?;
    assert!(Arc::ptr_eq(&bundle.subtasks()[0], &model));
    assert_eq!(model.state().total_bytes, total_bytes);
    assert_eq!(bundle.state().total_bytes, total_bytes);
    assert_eq!(model.state().phase, DownloadPhase::NotDownloaded {});

    let mut progress = model.progress();
    model.download().await?;
    wait_for_state(&model, &mut progress, |state| {
        assert_sequential(&model, state, &mut last_downloaded_bytes);
        matches!(state.phase, DownloadPhase::Downloading {}) && state.downloaded_bytes >= total_bytes / 4
    })
    .await;

    model.pause().await?;
    let paused = wait_for_state(&model, &mut progress, |state| matches!(state.phase, DownloadPhase::Paused {})).await;
    assert!(paused.downloaded_bytes >= total_bytes / 4);
    assert_eq!(bundle.state().phase, DownloadPhase::Paused {});

    drop(progress);
    drop(bundle);
    drop(model);
    let model = manager.download_task(request).await?;
    assert_eq!(model.state().phase, DownloadPhase::Paused {});
    assert_eq!(model.state().downloaded_bytes, paused.downloaded_bytes);

    let mut progress = model.progress();
    model.download().await?;
    let downloaded = wait_for_state(&model, &mut progress, |state| {
        assert_sequential(&model, state, &mut last_downloaded_bytes);
        matches!(state.phase, DownloadPhase::Downloaded {})
    })
    .await;
    assert_eq!(downloaded.downloaded_bytes, total_bytes);
    assert_eq!(downloaded.total_bytes, total_bytes);
    for served in mock.files.iter() {
        let destination = directory.path().join(&served.name);
        assert_eq!(tokio::fs::read(&destination).await?, served.bytes.to_vec());
        assert!(!artifact_path(&destination, "checksum").exists());
    }

    model.delete().await?;
    assert_eq!(model.state().phase, DownloadPhase::NotDownloaded {});
    assert_eq!(model.state().downloaded_bytes, 0);
    for served in mock.files.iter() {
        let destination = directory.path().join(&served.name);
        assert!(!destination.exists());
        assert!(!artifact_path(&destination, "checksum").exists());
        assert!(!artifact_path(&destination, "lock").exists());
    }

    let first = mock.files.first().expect("mock files are served");
    let destination = directory.path().join(&first.name);
    let expected_bytes = Some(first.size);
    let conflicting_url =
        manager.download_task(file_request("http://example.invalid/other", &destination, expected_bytes)).await;
    assert!(matches!(conflicting_url, Err(DownloadError::ConflictingConfig(_))));
    let conflicting_size = manager.download_task(file_request(&first.url, &destination, Some(1))).await;
    assert!(matches!(conflicting_size, Err(DownloadError::ConflictingConfig(_))));
    let same = file_request(&first.url, &destination, expected_bytes);
    let (task_a, task_b) = tokio::join!(manager.download_task(same.clone()), manager.download_task(same));
    assert!(Arc::ptr_eq(&task_a?, &task_b?));
    Ok(())
}

#[rstest]
#[case::universal(DownloadManagerType::Universal, "part")]
#[cfg_attr(target_vendor = "apple", case::native(DownloadManagerType::Native, "resume_data"))]
#[tokio::test(flavor = "multi_thread")]
async fn startup_reconciliation(
    #[case] kind: DownloadManagerType,
    #[case] resume_artifact_extension: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    let mock = MockFiles::start().await?;
    let served = mock.file("config.json")?;
    let size = Some(served.size);
    let manager = manager(kind);
    let request = |destination: &Path| file_request(&served.url, destination, size);

    let valid = tempfile::tempdir()?;
    let destination = valid.path().join(&served.name);
    let artifact = artifact_path(&destination, resume_artifact_extension);
    tokio::fs::write(&destination, served.bytes.as_ref()).await?;
    tokio::fs::write(&artifact, b"partial").await?;
    let task = manager.download_task(request(&destination)).await?;
    assert_eq!(task.state().phase, DownloadPhase::Downloaded {});
    assert!(!artifact.exists());
    assert!(!artifact_path(&destination, "checksum").exists());

    // Crash leftovers and truncated files cannot be loaded as completed models.
    for actual_size in [served.size - 1, served.size + 1] {
        let incomplete = tempfile::tempdir()?;
        let destination = incomplete.path().join(&served.name);
        tokio::fs::File::create(&destination).await?.set_len(actual_size).await?;
        let task = manager.download_task(request(&destination)).await?;
        assert_eq!(task.state().phase, DownloadPhase::NotDownloaded {});
        assert!(!destination.exists());
    }

    let folder = tempfile::tempdir()?;
    let destination = folder.path().join(&served.name);
    tokio::fs::create_dir(&destination).await?;
    let task = manager.download_task(file_request(&served.url, &destination, None)).await?;
    assert_eq!(task.state().phase, DownloadPhase::NotDownloaded {});

    let locked = tempfile::tempdir()?;
    let destination = locked.path().join(&served.name);
    let artifact = artifact_path(&destination, resume_artifact_extension);
    tokio::fs::write(&destination, b"corrupt").await?;
    tokio::fs::write(&artifact, b"partial").await?;
    let lock = foreign_lock(&destination).await;
    let group = manager
        .download_task(
            DownloadTaskRequest::group()
                .destination(locked.path())
                .subrequests(vec![file_request(&served.url, Path::new(&served.name), size)])
                .build(),
        )
        .await?;
    assert!(matches!(group.state().phase, DownloadPhase::Locked { .. }));
    assert!(matches!(group.delete().await, Err(DownloadError::Lock(LockError::LockedByOther { .. }))));
    assert!(destination.exists());
    assert!(artifact.exists());
    let mut progress = group.progress();
    if kind == DownloadManagerType::Universal {
        leave_partial(&destination, b"partial-and-more", Some(b"partial-and-more".len())).await;
        wait_for_state(&group, &mut progress, |state| state.downloaded_bytes == b"partial-and-more".len() as i64).await;
    }
    drop(lock);
    wait_for_state(&group, &mut progress, |state| matches!(state.phase, DownloadPhase::Paused {})).await;
    assert!(!destination.exists());
    assert!(artifact.exists());

    let paused = tempfile::tempdir()?;
    let destination = paused.path().join(&served.name);
    let artifact = artifact_path(&destination, resume_artifact_extension);
    tokio::fs::write(&artifact, b"partial").await?;
    let task = manager.download_task(request(&destination)).await?;
    assert_eq!(task.state().phase, DownloadPhase::Paused {});
    task.delete().await?;
    assert_eq!(task.state().phase, DownloadPhase::NotDownloaded {});
    assert!(!artifact.exists());

    let empty = tempfile::tempdir()?;
    let destination = empty.path().join(&served.name);
    tokio::fs::write(artifact_path(&destination, resume_artifact_extension), b"").await?;
    let task = manager.download_task(request(&destination)).await?;
    assert_eq!(task.state().phase, DownloadPhase::Paused {});
    let mut progress = task.progress();
    task.download().await?;
    wait_for_state(&task, &mut progress, |state| matches!(state.phase, DownloadPhase::Downloaded {})).await;
    assert_eq!(tokio::fs::read(&destination).await?, served.bytes.to_vec());
    Ok(())
}

#[rstest]
#[case::universal(DownloadManagerType::Universal)]
#[cfg_attr(target_vendor = "apple", case::native(DownloadManagerType::Native))]
#[tokio::test(flavor = "multi_thread")]
async fn failures(#[case] kind: DownloadManagerType) -> Result<(), Box<dyn std::error::Error>> {
    let manager = manager(kind);

    let directory = tempfile::tempdir()?;

    let truncated = MockFiles::start_with(Behavior::TRUNCATE_BODY).await?;
    let served = truncated.file("config.json")?;
    let destination = directory.path().join(&served.name);
    let task = manager.download_task(file_request(&served.url, &destination, Some(served.size))).await?;
    let mut progress = task.progress();
    task.download().await?;
    let state = wait_for_state(&task, &mut progress, |state| {
        matches!(state.phase, DownloadPhase::Downloaded {} | DownloadPhase::Error { .. })
    })
    .await;
    assert!(
        matches!(state.phase, DownloadPhase::Error { .. }),
        "truncated body must surface as Error, got {:?}",
        state.phase
    );
    Ok(())
}

#[rstest]
#[case::universal(DownloadManagerType::Universal)]
#[tokio::test(flavor = "multi_thread")]
async fn download_error_preserves_resume_artifact(
    #[case] kind: DownloadManagerType
) -> Result<(), Box<dyn std::error::Error>> {
    let server = MockServer::start().await;
    Mock::given(method("GET")).respond_with(ResponseTemplate::new(500)).mount(&server).await;

    let dir = tempfile::tempdir()?;
    let destination = dir.path().join("file.bin");
    let artifact = artifact_path(&destination, "part");
    leave_partial(&destination, b"partial", Some(b"partial".len())).await;

    let manager = manager(kind);
    let task =
        manager.download_task(file_request(&format!("{}/file.bin", server.uri()), &destination, Some(100))).await?;
    let mut progress = task.progress();
    task.download().await?;

    let state = wait_for_state(&task, &mut progress, |s| matches!(s.phase, DownloadPhase::Error { .. })).await;
    assert_eq!(state.downloaded_bytes, b"partial".len() as i64);
    assert_eq!(tokio::fs::read(&artifact).await?, b"partial");
    Ok(())
}

#[rstest]
#[case::universal(DownloadManagerType::Universal)]
#[cfg_attr(target_vendor = "apple", case::native(DownloadManagerType::Native))]
#[tokio::test(flavor = "multi_thread")]
async fn declared_size_must_match(#[case] kind: DownloadManagerType) -> Result<(), Box<dyn std::error::Error>> {
    let manager = manager(kind);
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/model.bin"))
        .respond_with(ResponseTemplate::new(200).set_body_bytes(HELLO))
        .mount(&server)
        .await;
    let directory = tempfile::tempdir()?;
    for expected in [HELLO.len() - 1, HELLO.len(), HELLO.len() + 1] {
        let destination = directory.path().join(expected.to_string());
        let task = manager
            .download_task(file_request(&format!("{}/model.bin", server.uri()), &destination, Some(expected as u64)))
            .await?;
        let mut progress = task.progress();
        task.download().await?;
        let state = wait_for_state(&task, &mut progress, |state| {
            matches!(state.phase, DownloadPhase::Downloaded {} | DownloadPhase::Error { .. })
        })
        .await;
        if expected == HELLO.len() {
            assert_eq!(state.phase, DownloadPhase::Downloaded {});
            assert_eq!(tokio::fs::read(&destination).await?, HELLO);
        } else {
            assert!(matches!(state.phase, DownloadPhase::Error { .. }));
            assert!(!destination.exists());
        }
    }
    Ok(())
}

#[rstest]
#[case::universal(DownloadManagerType::Universal, "part")]
#[cfg_attr(target_vendor = "apple", case::native(DownloadManagerType::Native, "resume_data"))]
#[tokio::test(flavor = "multi_thread")]
async fn shutdown_and_locks(
    #[case] kind: DownloadManagerType,
    #[case] resume_artifact_extension: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    let mock = MockFiles::start_with(Behavior::THROTTLED).await?;
    let served = mock.file("tokenizer.json")?;
    let directory = tempfile::tempdir()?;
    let destination = directory.path().join(&served.name);
    let lock = artifact_path(&destination, "lock");
    let artifact = artifact_path(&destination, resume_artifact_extension);
    let request = || file_request(&served.url, &destination, Some(served.size));

    let manager_a = manager(kind);
    let task_a = manager_a.download_task(request()).await?;
    let mut progress_a = task_a.progress();
    task_a.download().await?;
    wait_for_state(&task_a, &mut progress_a, |state| {
        matches!(state.phase, DownloadPhase::Downloading {}) && state.downloaded_bytes > 0
    })
    .await;
    assert!(lock.exists());

    let manager_b = manager(kind);
    let task_b = manager_b.download_task(request()).await?;
    assert!(matches!(task_b.state().phase, DownloadPhase::Locked { .. }));
    drop(task_b);
    drop(manager_b);
    assert_eq!(task_a.state().phase, DownloadPhase::Downloading {});

    drop(progress_a);
    drop(task_a);
    drop(manager_a);
    timeout(Duration::from_secs(2), async {
        let probe = LockOwner {
            manager_id: "probe".to_string(),
            instance_id: Uuid::new_v4(),
        };
        while DestinationLock::foreign_owner(&destination, &probe).await.is_some() {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await?;
    assert!(artifact.exists());
    let size_at_release = artifact.metadata()?.len();
    tokio::time::sleep(Duration::from_millis(200)).await;
    assert_eq!(artifact.metadata()?.len(), size_at_release);
    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn universal_resume() -> Result<(), Box<dyn std::error::Error>> {
    let manager = manager(DownloadManagerType::Universal);
    let full_bytes: &[u8] = b"abcdefghij";
    let partial_bytes: &[u8] = b"abcde";

    let ignoring_range = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/model.bin"))
        .respond_with(ResponseTemplate::new(200).set_body_bytes(full_bytes))
        .mount(&ignoring_range)
        .await;
    let directory = tempfile::tempdir()?;
    let destination = directory.path().join("model.bin");
    leave_partial(&destination, partial_bytes, Some(partial_bytes.len())).await;
    let task = manager
        .download_task(file_request(
            &format!("{}/model.bin", ignoring_range.uri()),
            &destination,
            Some(full_bytes.len() as u64),
        ))
        .await?;
    assert_eq!(task.state().phase, DownloadPhase::Paused {});
    let mut progress = task.progress();
    task.download().await?;
    wait_for_state(&task, &mut progress, |state| matches!(state.phase, DownloadPhase::Downloaded {})).await;
    assert_eq!(tokio::fs::read(&destination).await?, full_bytes);

    let misaligned = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/model.bin"))
        .respond_with(
            ResponseTemplate::new(206)
                .set_body_bytes(partial_bytes)
                .insert_header("Content-Range", format!("bytes 0-{}/{}", full_bytes.len() - 1, full_bytes.len())),
        )
        .mount(&misaligned)
        .await;
    let directory = tempfile::tempdir()?;
    let destination = directory.path().join("model.bin");
    leave_partial(&destination, partial_bytes, Some(partial_bytes.len())).await;
    let task = manager
        .download_task(file_request(
            &format!("{}/model.bin", misaligned.uri()),
            &destination,
            Some(full_bytes.len() as u64),
        ))
        .await?;
    assert_eq!(task.state().phase, DownloadPhase::Paused {});
    let mut progress = task.progress();
    task.download().await?;
    let state = wait_for_state(&task, &mut progress, |state| matches!(state.phase, DownloadPhase::Error { .. })).await;
    let DownloadPhase::Error {
        message,
    } = state.phase
    else {
        panic!("expected an error phase, got {:?}", state.phase)
    };
    assert!(message.contains("starting at"), "unexpected error: {message}");
    assert!(!destination.exists());
    Ok(())
}

#[rstest]
#[case::universal(DownloadManagerType::Universal)]
#[cfg_attr(target_vendor = "apple", case::native(DownloadManagerType::Native))]
#[tokio::test(flavor = "multi_thread")]
async fn locked_takeover(#[case] kind: DownloadManagerType) -> Result<(), Box<dyn std::error::Error>> {
    let mock = MockFiles::start().await?;
    let directory = tempfile::tempdir()?;
    let manager = manager(kind);
    let first = mock.files.first().ok_or("mock files are served")?;
    let lock = foreign_lock(&directory.path().join(&first.name)).await;
    let group = manager.download_task(model_request(&mock, directory.path())).await?;
    let mut progress = group.progress();
    group.download().await?;
    assert!(matches!(group.state().phase, DownloadPhase::Locked { .. }));
    drop(lock);
    wait_for_state(&group, &mut progress, |state| matches!(state.phase, DownloadPhase::Downloaded {})).await;
    for served in mock.files.iter() {
        assert_eq!(tokio::fs::read(directory.path().join(&served.name)).await?, served.bytes.to_vec());
    }
    Ok(())
}

#[rstest]
#[case::universal(DownloadManagerType::Universal)]
#[cfg_attr(target_vendor = "apple", case::native(DownloadManagerType::Native))]
#[tokio::test(flavor = "multi_thread")]
async fn ancestor_destination_rejected(#[case] kind: DownloadManagerType) -> Result<(), Box<dyn std::error::Error>> {
    let directory = tempfile::tempdir()?;
    let request = DownloadTaskRequest::group()
        .destination(directory.path())
        .subrequests(vec![file_request("http://127.0.0.1/unused", directory.path(), None)])
        .build();
    let result = timeout(Duration::from_secs(5), manager(kind).download_task(request)).await?;
    assert!(matches!(result, Err(DownloadError::ConflictingConfig(_))));
    Ok(())
}

#[rstest]
#[case::universal(DownloadManagerType::Universal)]
#[cfg_attr(target_vendor = "apple", case::native(DownloadManagerType::Native))]
#[tokio::test(flavor = "multi_thread")]
async fn bearer_token(#[case] kind: DownloadManagerType) -> Result<(), Box<dyn std::error::Error>> {
    let manager = manager(kind);
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/private"))
        .and(header("authorization", "Bearer secret"))
        .respond_with(ResponseTemplate::new(200).set_body_bytes(HELLO))
        .mount(&server)
        .await;
    let directory = tempfile::tempdir()?;
    let request = |name: &str, token: Option<&str>| {
        DownloadTaskRequest::file()
            .destination(directory.path().join(name))
            .source_url(format!("{}/private", server.uri()))
            .maybe_bearer_token(token.map(str::to_string))
            .expected_bytes(HELLO.len() as u64)
            .build()
    };

    let authenticated = manager.download_task(request("authenticated", Some("secret"))).await?;
    assert!(!format!("{:?}", authenticated.request()).contains("secret"));
    let mut progress = authenticated.progress();
    authenticated.download().await?;
    wait_for_state(&authenticated, &mut progress, |state| matches!(state.phase, DownloadPhase::Downloaded {})).await;
    assert_eq!(tokio::fs::read(directory.path().join("authenticated")).await?, HELLO);

    let anonymous = manager.download_task(request("anonymous", None)).await?;
    let mut progress = anonymous.progress();
    anonymous.download().await?;
    wait_for_state(&anonymous, &mut progress, |state| matches!(state.phase, DownloadPhase::Error { .. })).await;
    assert!(!directory.path().join("anonymous").exists());

    let insecure = manager
        .download_task(
            DownloadTaskRequest::file()
                .destination(directory.path().join("insecure"))
                .source_url("http://example.invalid/private")
                .bearer_token("secret".to_string())
                .build(),
        )
        .await;
    assert!(matches!(insecure, Err(DownloadError::InsecureRequest(_))));
    Ok(())
}

/// After a power loss a partial file can be as long as it was while its end holds something else.
/// Only the part of it that was flushed before is built upon.
#[tokio::test(flavor = "multi_thread")]
async fn universal_resume_trusts_only_flushed_bytes() -> Result<(), Box<dyn std::error::Error>> {
    let mock = MockFiles::start().await?;
    let served = mock.file("config.json")?;
    let manager = manager(DownloadManagerType::Universal);
    let flushed = 1000;
    let mut damaged = served.bytes[..40_000].to_vec();
    damaged[flushed..].fill(0);

    // (what was recorded as flushed, where the transfer must continue from)
    for (case, (recorded, continued_from)) in
        [(Some(flushed), Some(flushed)), (None, None), (Some(damaged.len() + 1), None)].into_iter().enumerate()
    {
        let directory = tempfile::tempdir()?;
        let destination = directory.path().join(&served.name);
        leave_partial(&destination, &damaged, recorded).await;
        let requests_before = mock.requests(&served.name).len();

        let task = manager.download_task(file_request(&served.url, &destination, Some(served.size))).await?;
        assert_eq!(task.state().phase, DownloadPhase::Paused {});
        assert_eq!(task.state().downloaded_bytes, continued_from.unwrap_or(0) as i64, "case {case}");
        let mut progress = task.progress();
        task.download().await?;
        wait_for_state(&task, &mut progress, |state| matches!(state.phase, DownloadPhase::Downloaded {})).await;

        assert_eq!(tokio::fs::read(&destination).await?, served.bytes.to_vec(), "case {case}");
        let requests = &mock.requests(&served.name)[requests_before..];
        assert_eq!(requests.len(), 1, "case {case}");
        assert_eq!(requests[0].range, continued_from.map(|offset| format!("bytes={offset}-")), "case {case}");
        let leftovers = std::fs::read_dir(directory.path())?.count();
        assert_eq!(leftovers, 1, "only the destination remains, case {case}");
    }
    Ok(())
}

/// A paused transfer records exactly what it wrote, and the next one continues from there.
#[tokio::test(flavor = "multi_thread")]
async fn universal_pause_flushes_what_it_wrote() -> Result<(), Box<dyn std::error::Error>> {
    let mock = MockFiles::start_with(Behavior::THROTTLED).await?;
    let served = mock.file("tokenizer.json")?;
    let directory = tempfile::tempdir()?;
    let destination = directory.path().join(&served.name);
    let artifact = artifact_path(&destination, "part");
    let manager = manager(DownloadManagerType::Universal);

    let task = manager.download_task(file_request(&served.url, &destination, Some(served.size))).await?;
    let mut progress = task.progress();
    task.download().await?;
    wait_for_state(&task, &mut progress, |state| state.downloaded_bytes > 0).await;
    task.pause().await?;

    let written = tokio::fs::read(&artifact).await?;
    let recorded: usize = tokio::fs::read_to_string(artifact_path(&artifact, "synced")).await?.parse()?;
    assert_eq!(recorded, written.len());
    assert_eq!(written, served.bytes[..written.len()]);
    assert_eq!(task.state().downloaded_bytes, written.len() as i64);

    task.download().await?;
    wait_for_state(&task, &mut progress, |state| matches!(state.phase, DownloadPhase::Downloaded {})).await;
    assert_eq!(tokio::fs::read(&destination).await?, served.bytes.to_vec());
    assert_eq!(mock.requests(&served.name).last().unwrap().range, Some(format!("bytes={recorded}-")));
    Ok(())
}
