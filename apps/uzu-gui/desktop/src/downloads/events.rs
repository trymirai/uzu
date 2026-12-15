use tauri::{AppHandle, Manager};
use uzu::storage::{DownloadPhase, DownloadState};

/// What a change of a model's download state is worth telling the user about.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum Milestone {
    Started,
    Finished,
    Failed(String),
}

/// The milestone `state` marks when it follows `previous`. A model's first known state marks
/// none: it reports what was already there.
pub(super) fn milestone(
    previous: Option<&DownloadPhase>,
    state: &DownloadState,
) -> Option<Milestone> {
    let previous = previous?;
    if std::mem::discriminant(previous) == std::mem::discriminant(&state.phase) {
        return None;
    }
    match &state.phase {
        DownloadPhase::Downloading {} => Some(Milestone::Started),
        DownloadPhase::Downloaded {} => Some(Milestone::Finished),
        DownloadPhase::Error {
            message,
        } => Some(Milestone::Failed(message.clone())),
        DownloadPhase::NotDownloaded {} | DownloadPhase::Waiting {} => None,
    }
}

pub(super) fn announce(
    app: &AppHandle,
    identifier: &str,
    milestone: &Milestone,
) {
    match milestone {
        Milestone::Started => {},
        Milestone::Finished => {
            crate::logger::info(
                "download:state",
                Some(serde_json::json!({ "identifier": identifier, "kind": "done" })),
            );
            notify_download(app, "Model downloaded", identifier);
        },
        Milestone::Failed(error) => {
            crate::logger::error(
                "download:state",
                Some(serde_json::json!({ "identifier": identifier, "kind": "error", "error": error })),
            );
            notify_download(app, "Download failed", error);
        },
    }
}

// In-view progress already shows the outcome; notify only when the window is out of sight.
fn can_notify(app: &AppHandle) -> bool {
    let Some(window) = app.get_webview_window("main") else {
        return false;
    };
    window.is_minimized().unwrap_or(false)
        || !window.is_visible().unwrap_or(true)
        || !window.is_focused().unwrap_or(true)
}

fn notify_download(
    app: &AppHandle,
    title: &str,
    body: &str,
) {
    if !can_notify(app) {
        return;
    }
    use tauri_plugin_notification::NotificationExt;
    let _ = app.notification().builder().title(title).body(body).show();
}

#[cfg(test)]
mod tests {
    use super::*;

    fn state(phase: DownloadPhase) -> DownloadState {
        DownloadState {
            phase,
            downloaded_bytes: 10,
            total_bytes: Some(100),
        }
    }

    #[test]
    fn milestones_are_changes_of_phase_and_not_first_sightings() {
        let downloading = DownloadPhase::Downloading {};
        let failed = DownloadPhase::Error {
            message: "The network connection was lost.".into(),
        };
        let stopped = DownloadPhase::NotDownloaded {};

        assert_eq!(milestone(None, &state(DownloadPhase::Downloaded {})), None);
        assert_eq!(milestone(Some(&downloading), &state(DownloadPhase::Downloaded {})), Some(Milestone::Finished));
        assert_eq!(milestone(Some(&stopped), &state(downloading.clone())), Some(Milestone::Started));
        assert_eq!(milestone(Some(&downloading), &state(downloading.clone())), None, "progress is no milestone");
        assert_eq!(
            milestone(Some(&downloading), &state(failed.clone())),
            Some(Milestone::Failed("The network connection was lost.".into()))
        );
        assert_eq!(milestone(Some(&failed), &state(failed.clone())), None);
        assert_eq!(milestone(Some(&downloading), &state(stopped)), None);
        assert_eq!(milestone(Some(&downloading), &state(DownloadPhase::Waiting {})), None);
    }
}
