use std::{future::Future, time::Duration};

use uzu::engine::Engine;

/// Stopping is usually over before it is worth mentioning.
const NOTICE_DELAY: Duration = Duration::from_millis(300);
const PATIENCE: Duration = Duration::from_secs(10);

#[derive(Debug, PartialEq, Eq)]
enum Outcome {
    Finished,
    Interrupted,
    TimedOut,
}

/// Stops the engine's downloads before the process exits, so that the next run continues them
/// from where they are. Ctrl+C, or too long a wait, exits without it.
pub async fn stop_downloads(engine: &Engine) {
    let interrupt = async {
        if tokio::signal::ctrl_c().await.is_err() {
            std::future::pending::<()>().await;
        }
    };
    let notice = || eprintln!("Saving download progress… Press Ctrl+C to quit now.");
    match settle(engine.stop_downloads(), interrupt, NOTICE_DELAY, PATIENCE, notice).await {
        Outcome::Finished => {},
        Outcome::Interrupted => eprintln!("Quit before all download progress was saved."),
        Outcome::TimedOut => eprintln!("Saving download progress took too long; quit without it."),
    }
}

/// Waits for `work`, saying so through `notice` once it has taken `notice_after`, until
/// `interrupt` completes or `give_up_after` has passed.
async fn settle(
    work: impl Future<Output = ()>,
    interrupt: impl Future<Output = ()>,
    notice_after: Duration,
    give_up_after: Duration,
    notice: impl FnOnce(),
) -> Outcome {
    tokio::pin!(work, interrupt);
    let give_up = tokio::time::sleep(give_up_after);
    tokio::pin!(give_up);
    tokio::select! {
        () = &mut work => return Outcome::Finished,
        () = &mut interrupt => return Outcome::Interrupted,
        () = tokio::time::sleep(notice_after) => notice(),
    }
    tokio::select! {
        () = &mut work => Outcome::Finished,
        () = &mut interrupt => Outcome::Interrupted,
        () = &mut give_up => Outcome::TimedOut,
    }
}

#[cfg(test)]
mod tests {
    use std::{
        future::{pending, ready},
        sync::atomic::{AtomicBool, Ordering},
    };

    use tokio::time::sleep;

    use super::*;

    const SOON: Duration = Duration::from_millis(20);
    const LATER: Duration = Duration::from_millis(200);
    const NEVER: Duration = Duration::from_secs(60);

    #[tokio::test]
    async fn quick_stop_goes_unmentioned() {
        let noticed = AtomicBool::new(false);
        let outcome = settle(ready(()), pending(), SOON, NEVER, || noticed.store(true, Ordering::SeqCst)).await;
        assert_eq!(outcome, Outcome::Finished);
        assert!(!noticed.load(Ordering::SeqCst));
    }

    #[tokio::test]
    async fn slow_stop_is_announced_and_waited_for() {
        let noticed = AtomicBool::new(false);
        let outcome = settle(sleep(LATER), pending(), SOON, NEVER, || noticed.store(true, Ordering::SeqCst)).await;
        assert_eq!(outcome, Outcome::Finished);
        assert!(noticed.load(Ordering::SeqCst));
    }

    #[tokio::test]
    async fn interrupt_ends_the_wait_before_and_after_the_notice() {
        assert_eq!(settle(pending(), ready(()), LATER, NEVER, || {}).await, Outcome::Interrupted);
        assert_eq!(settle(pending(), sleep(LATER), SOON, NEVER, || {}).await, Outcome::Interrupted);
    }

    #[tokio::test]
    async fn stop_that_never_ends_is_given_up_on() {
        assert_eq!(settle(pending(), pending(), SOON, LATER, || {}).await, Outcome::TimedOut);
    }
}
