use std::{collections::HashMap, io, ops::Range};

use crate::{
    backends::Backend,
    data_type::DataType,
    safetensors::{DiskArray, ParameterLoaderError, ParameterTree},
    utils::{file::PendingRead, size_for_shape::size_for_shape},
};

/// Like [`EmbeddingTable`](super::embedding_table::EmbeddingTable), but stored on disk, one tensor at a time.
pub struct EmbeddingTableDisk {
    records: DiskArray,
    num_rows: u32,
    row_size: usize,
}

impl EmbeddingTableDisk {
    pub fn load<B: Backend>(
        name: &str,
        [num_rows, columns]: [u32; 2],
        data_type: DataType,
        tree: &ParameterTree<'_, B>,
    ) -> Result<Self, ParameterLoaderError<B>> {
        Ok(Self {
            records: tree.claim(name, &[num_rows, columns], data_type)?,
            num_rows,
            row_size: size_for_shape(&[columns], data_type),
        })
    }

    pub fn row_size(&self) -> usize {
        self.row_size
    }

    fn row_range(
        &self,
        id: u32,
    ) -> Range<u64> {
        assert!(id < self.num_rows, "row {id} out of range for a table with {} rows", self.num_rows);
        let start = id as u64 * self.row_size as u64;
        start..start + self.row_size as u64
    }

    /// Reads only the rows `ahead` doesn't.
    pub fn start_lookup(
        &self,
        ids: &[u32],
        ahead: Option<PendingLookup>,
    ) -> PendingLookup {
        let (mut unique_index, mut reads) = match ahead {
            Some(ahead) => {
                assert_eq!(ahead.row_size, self.row_size);
                (ahead.unique_index, ahead.reads)
            },
            None => (HashMap::new(), Vec::new()),
        };
        let mut new_ranges = Vec::new();
        let unique_indices = ids
            .iter()
            .map(|&id| {
                let next = unique_index.len();
                *unique_index.entry(id).or_insert_with(|| {
                    new_ranges.push(self.row_range(id));
                    next
                })
            })
            .collect();
        if !new_ranges.is_empty() {
            reads.push(self.records.start_read_ranges(new_ranges));
        }
        PendingLookup {
            row_size: self.row_size,
            unique_indices,
            unique_index,
            reads,
        }
    }
}

pub struct PendingLookup {
    row_size: usize,
    /// Each id's row index in `reads`.
    unique_indices: Vec<usize>,
    /// Row id to row index in `reads`.
    unique_index: HashMap<u32, usize>,
    reads: Vec<PendingRead>,
}

impl PendingLookup {
    /// Returns the rows in id order.
    pub fn finish(self) -> io::Result<Vec<u8>> {
        let mut unique_rows = Vec::new();
        for read in self.reads {
            unique_rows.extend(read.wait()?);
        }
        let mut rows = Vec::with_capacity(self.unique_indices.len() * self.row_size);
        for index in self.unique_indices {
            rows.extend_from_slice(&unique_rows[index]);
        }
        Ok(rows)
    }
}

#[cfg(test)]
#[path = "../../unit/encodable_block/embedding_table_disk_test.rs"]
mod tests;
