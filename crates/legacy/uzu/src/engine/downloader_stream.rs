use tokio::sync::watch;

use crate::{helpers::SharedAccess, storage::DownloadState};

/// The states of a model while work on it is in progress, ending with the state it settles in.
/// A model nothing is being done to yields no states.
#[mirai_bindings::export(Class(Stream))]
#[derive(Clone)]
pub struct DownloaderStream {
    states: SharedAccess<States>,
}

enum States {
    Unread(watch::Receiver<DownloadState>),
    Following(watch::Receiver<DownloadState>),
    Ended,
}

impl DownloaderStream {
    pub(crate) fn new(states: watch::Receiver<DownloadState>) -> Self {
        Self {
            states: SharedAccess::new(States::Unread(states)),
        }
    }

    pub(crate) fn empty() -> Self {
        Self {
            states: SharedAccess::new(States::Ended),
        }
    }
}

#[mirai_bindings::export(Implementation)]
impl DownloaderStream {
    #[mirai_bindings::export(Method(StreamNext))]
    pub async fn next(&self) -> Option<DownloadState> {
        let mut states = self.states.lock().await;
        let (mut receiver, was_in_progress) = match std::mem::replace(&mut *states, States::Ended) {
            States::Unread(receiver) => (receiver, false),
            States::Following(mut receiver) => {
                receiver.changed().await.ok()?;
                (receiver, true)
            },
            States::Ended => return None,
        };
        let state = receiver.borrow_and_update().clone();
        if state.is_in_progress() {
            *states = States::Following(receiver);
            Some(state)
        } else {
            was_in_progress.then_some(state)
        }
    }
}
