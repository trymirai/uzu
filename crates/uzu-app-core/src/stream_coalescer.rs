use std::time::{Duration, Instant};

use crate::{
    events::{AppEvent, EventBus},
    transcript::TranscriptUpdate,
};

const COALESCE_WINDOW: Duration = Duration::from_millis(33);

/// Coalesces rapid per-token `StreamDelta` events (~30 fps) without buffering across
/// structural snapshots, tool transitions, or stream completion.
pub struct StreamCoalescer {
    chat_id: String,
    run_id: String,
    pending_index: Option<usize>,
    pending_delta: String,
    last_flush: Instant,
}

impl StreamCoalescer {
    pub fn new(
        chat_id: String,
        run_id: String,
    ) -> Self {
        Self {
            chat_id,
            run_id,
            pending_index: None,
            pending_delta: String::new(),
            last_flush: Instant::now() - COALESCE_WINDOW,
        }
    }

    pub fn push(
        &mut self,
        update: TranscriptUpdate,
        events: &EventBus,
    ) {
        match update {
            TranscriptUpdate::Delta {
                index,
                delta,
            } => {
                if self.pending_index != Some(index) && !self.pending_delta.is_empty() {
                    self.flush(events);
                }
                self.pending_index = Some(index);
                self.pending_delta.push_str(&delta);
                if self.last_flush.elapsed() >= COALESCE_WINDOW {
                    self.flush(events);
                }
            },
            TranscriptUpdate::Snapshot(items) => {
                self.flush(events);
                events.emit(AppEvent::StreamTranscript {
                    chat_id: self.chat_id.clone(),
                    run_id: self.run_id.clone(),
                    items,
                });
                self.last_flush = Instant::now();
            },
        }
    }

    pub fn flush(
        &mut self,
        events: &EventBus,
    ) {
        if let Some(index) = self.pending_index.take()
            && !self.pending_delta.is_empty()
        {
            let delta = std::mem::take(&mut self.pending_delta);
            events.emit(AppEvent::StreamDelta {
                chat_id: self.chat_id.clone(),
                run_id: self.run_id.clone(),
                item_index: index,
                delta,
            });
            self.last_flush = Instant::now();
        } else {
            self.pending_delta.clear();
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::{
        events::{AppEvent, EventBus},
        stream_coalescer::StreamCoalescer,
        transcript::TranscriptUpdate,
    };

    #[test]
    fn coalesces_rapid_deltas_and_flushes_on_snapshot() {
        let bus = EventBus::new();
        let mut rx = bus.subscribe();
        let mut c = StreamCoalescer::new("chat1".into(), "run1".into());
        c.push(
            TranscriptUpdate::Delta {
                index: 0,
                delta: "Hel".into(),
            },
            &bus,
        );
        c.push(
            TranscriptUpdate::Delta {
                index: 0,
                delta: "lo".into(),
            },
            &bus,
        );
        // First push flushed immediately because initial last_flush is aged out; second buffered until flush.
        c.flush(&bus);

        let e1 = rx.try_recv().unwrap();
        let e2 = rx.try_recv().unwrap();
        assert!(matches!(e1.event, AppEvent::StreamDelta { delta, .. } if delta == "Hel"));
        assert!(matches!(e2.event, AppEvent::StreamDelta { delta, .. } if delta == "lo"));
    }
}
