use std::range::Range;

use rangemap::RangeSet;

use crate::backends::common::RowWrites;

#[derive(Debug, Clone, Copy)]
pub struct Access {
    pub range: Range<u64>,
    pub write: bool,
}

/// The bytes used since the last barrier, which tell whether the next dispatch can run alongside.
#[derive(Default)]
pub struct Hazards {
    reads: RangeSet<u64>,
    writes: RangeSet<u64>,
    pub row_writes: Option<RowWrites>,
}

impl Hazards {
    pub fn clear(&mut self) {
        self.reads.clear();
        self.writes.clear();
    }

    /// Records a dispatch. Returns whether it needs a barrier before it.
    pub fn dispatch(
        &mut self,
        accesses: &[Access],
    ) -> bool {
        let row_writes = self.row_writes;
        let accesses: Vec<_> = accesses
            .iter()
            .flat_map(|access| {
                let (first, end) = (access.range.start, access.range.end);
                let size = (end - first).max(1);
                let (row_bytes, stride) = row_writes
                    .filter(|rows| access.write && rows.range == access.range)
                    .map_or((size, size), |rows| (rows.row_bytes, rows.stride));
                (first..end).step_by(stride as usize).map(move |row| (row..(row + row_bytes).min(end), access.write))
            })
            .collect();
        // TODO: more fine grained barriers
        let conflict =
            accesses.iter().any(|(range, write)| self.writes.overlaps(range) || (*write && self.reads.overlaps(range)));
        if conflict {
            self.clear();
        }
        for (range, write) in accesses {
            if write {
                self.writes.insert(range);
            } else {
                self.reads.insert(range);
            }
        }
        conflict
    }
}

#[cfg(test)]
#[path = "../../../unit/backends/metal/hazards_test.rs"]
mod tests;
