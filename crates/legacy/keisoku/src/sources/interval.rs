use crate::{
    marker::{IntervalSet, Sample},
    sys::ioreport::{IoReport, IoReportGroups, RawIOReportSample},
};

pub struct IntervalEngine {
    ioreport: Option<IoReport>,
}

pub struct IntervalSnapshot {
    raw: Option<RawIOReportSample>,
}

impl IntervalEngine {
    pub fn new(groups: IoReportGroups) -> Self {
        Self {
            ioreport: (!groups.is_empty()).then(|| IoReport::for_groups(groups)).flatten(),
        }
    }

    pub fn is_available(&self) -> bool {
        self.ioreport.is_some()
    }

    pub fn snapshot(&self) -> IntervalSnapshot {
        IntervalSnapshot {
            raw: self.ioreport.as_ref().and_then(IoReport::snapshot),
        }
    }

    pub fn sample_delta<M: IntervalSet>(
        &self,
        start: &IntervalSnapshot,
        end: &IntervalSnapshot,
    ) -> Option<Sample<M>> {
        let (ioreport, start, end) = (self.ioreport.as_ref()?, start.raw.as_ref()?, end.raw.as_ref()?);
        let mut values = M::default_values();
        let sampled = ioreport.for_each_channel(start, end, |channel, raw| {
            M::apply(channel, raw, &mut values);
        });
        sampled.then(|| Sample::new(values))
    }
}
