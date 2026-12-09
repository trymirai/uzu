use std::{
    future::Future,
    sync::{Mutex, PoisonError},
};

use kiban::maybe::MaybeSend;
use tokio::sync::watch;

type Attempt<T, E> = watch::Receiver<Option<Result<T, E>>>;

/// A value loaded in the background, starting when this is created.
///
/// A load that succeeds is kept for good. One that fails is reported to those who were waiting
/// for it and then forgotten: the next request for the value starts another load.
pub struct Lazy<T, E> {
    start: Box<dyn Fn() -> Attempt<T, E> + Send + Sync>,
    attempt: Mutex<Attempt<T, E>>,
}

impl<T: Clone + Send + Sync + 'static, E: Clone + Send + Sync + 'static> Lazy<T, E> {
    pub fn new<F: Future<Output = Result<T, E>> + MaybeSend + 'static>(
        load: impl Fn() -> F + Send + Sync + 'static
    ) -> Self {
        let start = Box::new(move || {
            let (sender, attempt) = watch::channel(None);
            let load = load();
            kiban::rt::spawn(async move {
                sender.send_replace(Some(load.await));
            });
            attempt
        });
        Self {
            attempt: Mutex::new(start()),
            start,
        }
    }

    /// Waits for the value. `None` means the runtime shut down before the load ended.
    pub async fn get(&self) -> Option<Result<T, E>> {
        let mut attempt = {
            let mut attempt = self.attempt.lock().unwrap_or_else(PoisonError::into_inner);
            let over = match &*attempt.borrow() {
                Some(result) => result.is_err(),
                // A load that was torn down will never report.
                None => attempt.has_changed().is_err(),
            };
            if over {
                *attempt = (self.start)();
            }
            attempt.clone()
        };
        attempt.wait_for(Option::is_some).await.ok().and_then(|result| result.clone())
    }
}
