use core::marker::PhantomData;

use crate::{
    marker::{IntervalSet, Sample},
    sources::interval::{IntervalEngine, IntervalSnapshot},
};

/// Handle for measuring selected IOReport channels over a time window.
/// Create, use and drop it on the same thread.
#[must_use]
pub struct IntervalHandle<M: IntervalSet> {
    engine: IntervalEngine,
    baseline: Option<IntervalSnapshot>,
    marker: PhantomData<M>,
}

impl<M: IntervalSet> IntervalHandle<M> {
    pub fn new() -> Self {
        let _ = M::TYPE_MASK;
        Self {
            engine: IntervalEngine::new(M::GROUPS),
            baseline: None,
            marker: PhantomData,
        }
    }

    /// Calling again without [`stop`](Self::stop) restarts the interval.
    pub fn start(&mut self) {
        self.cancel();
        self.baseline = Some(self.engine.snapshot());
    }

    /// Returns `None` if no interval is active or IOReport cannot produce a reading.
    pub fn stop(&mut self) -> Option<Sample<M>> {
        let start = self.baseline.take()?;
        self.engine.sample_delta(&start, &self.engine.snapshot())
    }

    /// Reads the current interval and uses its end snapshot as the next baseline.
    pub fn split(&mut self) -> Option<Sample<M>> {
        let start = self.baseline.take()?;
        let end = self.engine.snapshot();
        let sample = self.engine.sample_delta(&start, &end);
        self.baseline = Some(end);
        sample
    }

    /// Whether the IOReport subscription was created successfully.
    pub fn is_available(&self) -> bool {
        self.engine.is_available()
    }

    pub fn is_active(&self) -> bool {
        self.baseline.is_some()
    }

    pub fn cancel(&mut self) {
        self.baseline = None;
    }
}
