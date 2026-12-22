use std::sync::{Mutex, PoisonError};

use shoji::types::model::{Model, ModelAccessibility, ModelIdentifier, ModelSource, RegistryProvider};
use tokio::sync::{Mutex as TokioMutex, broadcast, watch};
use tokio_util::sync::CancellationToken;

use super::{DownloadPhase, DownloadState, StorageError, hash::is_commit_hash, layout::Layout};

/// What a downloadable model points to: a repository at a commit.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Revision {
    pub repository: String,
    pub commit: String,
}

impl Revision {
    pub fn of(model: &Model) -> Result<(Self, RegistryProvider), StorageError> {
        match &model.accessibility {
            ModelAccessibility::OnDevice {
                source:
                    ModelSource::Registry {
                        commit_hash,
                        provider,
                    },
            } if is_commit_hash(commit_hash) => Ok((
                Self {
                    repository: model.identifier.clone(),
                    commit: commit_hash.clone(),
                },
                *provider,
            )),
            _ => Err(StorageError::UnsupportedModel {
                identifier: model.identifier.clone(),
            }),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OperationKind {
    Download,
    Delete,
}

pub type Outcome = watch::Receiver<Option<Result<(), StorageError>>>;

/// Work in the background that changes a checkout.
pub struct Operation {
    pub kind: OperationKind,
    pub cancel: CancellationToken,
    /// Set once the work has ended and its final state is published.
    pub outcome: Outcome,
}

impl Operation {
    fn is_running(&self) -> bool {
        // A task that was torn down without reporting an outcome is not running either.
        self.outcome.borrow().is_none() && self.outcome.has_changed().is_ok()
    }
}

/// What this engine knows and is doing about one revision.
pub struct Entry {
    pub revision: Revision,
    pub layout: Layout,
    /// Held while an operation is started or stopped, so that those do not interleave.
    pub control: TokioMutex<()>,
    state: watch::Sender<DownloadState>,
    events: broadcast::Sender<(ModelIdentifier, DownloadState)>,
    operation: Mutex<Option<Operation>>,
    failure: Mutex<Option<String>>,
}

impl Entry {
    pub fn new(
        revision: Revision,
        layout: Layout,
        state: DownloadState,
        events: broadcast::Sender<(ModelIdentifier, DownloadState)>,
    ) -> Self {
        Self {
            revision,
            layout,
            control: TokioMutex::new(()),
            state: watch::channel(state).0,
            events,
            operation: Mutex::new(None),
            failure: Mutex::new(None),
        }
    }

    pub fn state(&self) -> DownloadState {
        self.state.borrow().clone()
    }

    pub fn watch(&self) -> watch::Receiver<DownloadState> {
        self.state.subscribe()
    }

    pub fn publish(
        &self,
        state: DownloadState,
    ) {
        let changed = self.state.send_if_modified(|current| {
            let changed = *current != state;
            if changed {
                *current = state.clone();
            }
            changed
        });
        if changed {
            let _ = self.events.send((self.revision.repository.clone(), state));
        }
    }

    pub fn publish_phase(
        &self,
        phase: DownloadPhase,
    ) {
        self.publish(DownloadState {
            phase,
            ..self.state()
        });
    }

    /// Publishes what was read from disk, unless an operation has started since and knows better.
    pub fn publish_if_idle(
        &self,
        state: DownloadState,
    ) {
        let operation = self.operation();
        if !operation.as_ref().is_some_and(Operation::is_running) {
            self.publish(state);
        }
    }

    pub fn running(&self) -> Option<(OperationKind, Outcome)> {
        self.operation()
            .as_ref()
            .filter(|operation| operation.is_running())
            .map(|operation| (operation.kind, operation.outcome.clone()))
    }

    /// Makes `start` the entry's operation. `start` runs with the previous failure forgotten.
    pub fn run(
        &self,
        start: impl FnOnce() -> Operation,
    ) {
        let mut operation = self.operation();
        *self.failure() = None;
        *operation = Some(start());
    }

    /// Asks the running operation to wind down and waits until it has.
    pub async fn stop(&self) {
        let operation = self.operation().take();
        if let Some(mut operation) = operation {
            operation.cancel.cancel();
            let _ = operation.outcome.wait_for(Option::is_some).await;
        }
    }

    /// Asks the running operation to wind down without waiting for it. It still pauses its
    /// transfer before it lets go of the checkout, as it does when it is waited for.
    pub fn cancel(&self) {
        if let Some(operation) = self.operation().as_ref() {
            operation.cancel.cancel();
        }
    }

    pub fn fail(
        &self,
        message: String,
    ) {
        *self.failure() = Some(message);
    }

    pub fn last_failure(&self) -> Option<String> {
        self.failure().clone()
    }

    fn operation(&self) -> std::sync::MutexGuard<'_, Option<Operation>> {
        self.operation.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn failure(&self) -> std::sync::MutexGuard<'_, Option<String>> {
        self.failure.lock().unwrap_or_else(PoisonError::into_inner)
    }
}
