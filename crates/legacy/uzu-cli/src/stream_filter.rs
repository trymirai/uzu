//! Turns the engine's cumulative reply text into printable deltas, applying stop strings.

/// Tracks how much of a growing string has been emitted and cuts it at the first stop string.
pub struct DeltaPrinter {
    stops: Vec<String>,
    emitted: usize,
    stopped: bool,
}

impl DeltaPrinter {
    pub fn new(stops: Vec<String>) -> Self {
        Self {
            stops: stops.into_iter().filter(|stop| !stop.is_empty()).collect(),
            emitted: 0,
            stopped: false,
        }
    }

    pub fn stopped(&self) -> bool {
        self.stopped
    }

    /// Given the full text so far, returns the new text that is safe to print.
    /// While generating, a tail that could still turn into a stop string is held back.
    pub fn advance(
        &mut self,
        full: &str,
        finished: bool,
    ) -> String {
        if self.stopped {
            return String::new();
        }

        if let Some(cut) = self.stops.iter().filter_map(|stop| full.find(stop.as_str())).min() {
            self.stopped = true;
            return self.take(full, cut);
        }

        let mut safe = full.len();
        if !finished {
            // Never print a replacement character that may still be completed by the next token.
            safe = full.trim_end_matches('\u{fffd}').len();
            let hold = self.stops.iter().map(String::len).max().unwrap_or(0).saturating_sub(1);
            safe = safe.saturating_sub(hold);
            while safe > 0 && !full.is_char_boundary(safe) {
                safe -= 1;
            }
        }
        self.take(full, safe)
    }

    fn take(
        &mut self,
        full: &str,
        end: usize,
    ) -> String {
        if end <= self.emitted {
            return String::new();
        }
        let delta = full[self.emitted..end].to_string();
        self.emitted = end;
        delta
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn passes_text_through_without_stops() {
        let mut printer = DeltaPrinter::new(vec![]);
        assert_eq!(printer.advance("hel", false), "hel");
        assert_eq!(printer.advance("hello", false), "lo");
        assert_eq!(printer.advance("hello", true), "");
    }

    #[test]
    fn cuts_at_stop_string_split_across_tokens() {
        let mut printer = DeltaPrinter::new(vec!["User:".into()]);
        let mut out = String::new();
        for full in ["Hi", "Hi there\nUs", "Hi there\nUser", "Hi there\nUser: more"] {
            out += &printer.advance(full, false);
        }
        assert_eq!(out, "Hi there\n");
        assert!(printer.stopped());
        assert_eq!(printer.advance("Hi there\nUser: more and more", true), "");
    }

    #[test]
    fn flushes_held_back_tail_when_finished() {
        let mut printer = DeltaPrinter::new(vec!["STOP".into()]);
        assert_eq!(printer.advance("done ST", false), "done");
        assert_eq!(printer.advance("done ST", true), " ST");
    }

    #[test]
    fn multibyte_boundaries_are_respected() {
        let mut printer = DeltaPrinter::new(vec!["abcd".into()]);
        let out = printer.advance("héllo wörld", false);
        assert!("héllo wörld".starts_with(&out));
    }

    #[test]
    fn holds_back_incomplete_utf8() {
        let mut printer = DeltaPrinter::new(vec![]);
        assert_eq!(printer.advance("ok \u{fffd}", false), "ok ");
        assert_eq!(printer.advance("ok é", false), "é");
    }
}
