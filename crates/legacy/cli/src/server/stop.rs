//! Stop strings for `stop` in chat completion requests.

/// Gives a prefix-safe view of a growing reply: text is cut at the first stop string, and while
/// generating, a tail that could still become a stop string is held back.
pub struct StopWatcher {
    stops: Vec<String>,
    cut: Option<usize>,
}

impl StopWatcher {
    pub fn new(stops: Vec<String>) -> Self {
        Self {
            stops: stops.into_iter().filter(|stop| !stop.is_empty()).collect(),
            cut: None,
        }
    }

    pub fn is_active(&self) -> bool {
        !self.stops.is_empty()
    }

    /// True once a stop string has been seen. The caller should cancel generation.
    pub fn hit(&self) -> bool {
        self.cut.is_some()
    }

    /// Returns the part of `full` that is safe to expose. Always a prefix of `full`, and never
    /// shorter than a value returned for an earlier, shorter `full`.
    pub fn view<'a>(
        &mut self,
        full: &'a str,
        finished: bool,
    ) -> &'a str {
        if self.stops.is_empty() {
            return full;
        }
        if let Some(cut) = self.cut {
            return &full[..cut.min(full.len())];
        }
        if let Some(cut) = self.stops.iter().filter_map(|stop| full.find(stop.as_str())).min() {
            self.cut = Some(cut);
            return &full[..cut];
        }
        if finished {
            return full;
        }
        let hold = self.stops.iter().map(String::len).max().unwrap_or(0).saturating_sub(1);
        let mut end = full.len().saturating_sub(hold);
        while end > 0 && !full.is_char_boundary(end) {
            end -= 1;
        }
        &full[..end]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_stops_is_passthrough() {
        let mut watcher = StopWatcher::new(vec![]);
        assert_eq!(watcher.view("abc", false), "abc");
        assert!(!watcher.is_active());
    }

    #[test]
    fn cuts_and_stays_cut() {
        let mut watcher = StopWatcher::new(vec!["END".into()]);
        assert_eq!(watcher.view("hello EN", false), "hello ");
        assert_eq!(watcher.view("hello END and more", false), "hello ");
        assert!(watcher.hit());
        assert_eq!(watcher.view("hello END and more text", true), "hello ");
    }

    #[test]
    fn flushes_held_tail_at_end() {
        let mut watcher = StopWatcher::new(vec!["END".into()]);
        assert_eq!(watcher.view("abcE", false), "ab");
        assert_eq!(watcher.view("abcE", true), "abcE");
        assert!(!watcher.hit());
    }

    #[test]
    fn respects_char_boundaries() {
        let mut watcher = StopWatcher::new(vec!["xxxx".into()]);
        let view = watcher.view("héé", false);
        assert!("héé".starts_with(view));
    }
}
