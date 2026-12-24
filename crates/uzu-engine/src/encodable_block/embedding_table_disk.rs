use std::io;
#[cfg(not(target_arch = "wasm32"))]
use std::{collections::HashMap, ops::Range};

use thiserror::Error;

use crate::{
    backends::Backend,
    safetensors::{ParameterLoaderError, ParameterTree},
};
#[cfg(not(target_arch = "wasm32"))]
use crate::{data_type::DataType, safetensors::DiskArray, utils::file::PendingRead};

/// Like [`EmbeddingTable`](super::embedding_table::EmbeddingTable), but stored on disk (used for ngram embeddings).
#[cfg(not(target_arch = "wasm32"))]
pub struct EmbeddingTableDisk {
    records: DiskArray,
    num_rows: u32,
    row_size: usize,
}

// Uninhabited type on wasm
#[cfg(target_arch = "wasm32")]
pub enum EmbeddingTableDisk {}

#[derive(Debug, Error)]
pub enum EmbeddingTableDiskError<B: Backend> {
    #[error("On-disk embedding tables are not supported on this platform")]
    UnsupportedPlatform,
    #[error("ParameterLoader error: {0}")]
    ParameterLoaderError(#[from] ParameterLoaderError<B>),
}

#[cfg(target_arch = "wasm32")]
pub struct PendingLookup;

#[cfg(target_arch = "wasm32")]
impl EmbeddingTableDisk {
    pub fn load<B: Backend>(
        _: u32,
        _: usize,
        _: &ParameterTree<'_, B>,
    ) -> Result<Self, EmbeddingTableDiskError<B>> {
        Err(EmbeddingTableDiskError::UnsupportedPlatform)
    }

    pub fn start_lookup(
        &self,
        _: &[u32],
        _: Option<PendingLookup>,
    ) -> PendingLookup {
        match *self {}
    }
}

#[cfg(target_arch = "wasm32")]
impl PendingLookup {
    pub fn finish(self) -> io::Result<Vec<u8>> {
        Ok(Vec::new())
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl EmbeddingTableDisk {
    pub fn load<B: Backend>(
        num_rows: u32,
        row_size: usize,
        tree: &ParameterTree<'_, B>,
    ) -> Result<Self, EmbeddingTableDiskError<B>> {
        let records = tree.claim("records", &[num_rows, row_size as u32], DataType::U8)?;
        Ok(Self {
            records,
            num_rows,
            row_size,
        })
    }

    fn row_range(
        &self,
        id: u32,
    ) -> Range<u64> {
        assert!(id < self.num_rows, "n-gram id {id} out of range for a table with {} rows", self.num_rows);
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

#[cfg(not(target_arch = "wasm32"))]
pub struct PendingLookup {
    row_size: usize,
    /// Each id's row index in `reads`.
    unique_indices: Vec<usize>,
    /// Row id to row index in `reads`.
    unique_index: HashMap<u32, usize>,
    reads: Vec<PendingRead>,
}

#[cfg(not(target_arch = "wasm32"))]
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

#[cfg(all(test, not(target_arch = "wasm32")))]
#[path = "../../unit/encodable_block/embedding_table_disk_test.rs"]
mod tests;
