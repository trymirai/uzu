use std::io;
#[cfg(not(target_arch = "wasm32"))]
use std::{
    collections::HashMap,
    path::{Path, PathBuf},
    sync::Arc,
};

use thiserror::Error;

use crate::{
    backends::Backend,
    safetensors::{ParameterLoaderError, ParameterTree},
};
#[cfg(not(target_arch = "wasm32"))]
use crate::{
    data_type::DataType,
    utils::file::{self, open_random_access},
};

pub const RECORDS_TENSOR: &str = "records";

/// Like [`EmbeddingTable`](super::embedding_table::EmbeddingTable), but stored on disk (used for ngram embeddings).
#[cfg(not(target_arch = "wasm32"))]
pub struct EmbeddingTableDisk {
    file: Arc<std::fs::File>,
    range: std::range::Range<u64>,
    num_rows: u32,
    row_size: usize,
}

// Uninhabited type on wasm
#[cfg(target_arch = "wasm32")]
pub enum EmbeddingTableDisk {}

#[derive(Default)]
pub struct SharedFiles {
    #[cfg(not(target_arch = "wasm32"))]
    files: HashMap<PathBuf, Arc<std::fs::File>>,
}

#[cfg(not(target_arch = "wasm32"))]
impl SharedFiles {
    fn open(
        &mut self,
        path: &Path,
    ) -> io::Result<Arc<std::fs::File>> {
        if let Some(file) = self.files.get(path) {
            return Ok(file.clone());
        }
        let file = Arc::new(open_random_access(path)?);
        self.files.insert(path.to_path_buf(), file.clone());
        Ok(file)
    }
}

#[derive(Debug, Error)]
pub enum EmbeddingTableDiskError<B: Backend> {
    #[error("On-disk embedding tables are not supported on this platform")]
    UnsupportedPlatform,
    #[error("ParameterLoader error: {0}")]
    ParameterLoaderError(#[from] ParameterLoaderError<B>),
    #[error("Failed to open table: {0}")]
    Open(#[source] io::Error),
}

#[cfg(target_arch = "wasm32")]
impl EmbeddingTableDisk {
    pub async fn load<B: Backend>(
        _: u32,
        _: usize,
        _: &ParameterTree<'_, B>,
        _: &mut SharedFiles,
    ) -> Result<Self, EmbeddingTableDiskError<B>> {
        Err(EmbeddingTableDiskError::UnsupportedPlatform)
    }
}

#[cfg(target_arch = "wasm32")]
pub struct PendingLookup<'a>(std::marker::PhantomData<&'a EmbeddingTableDisk>);

#[cfg(target_arch = "wasm32")]
pub fn start_lookup<'a>(
    lookups: &[(&'a EmbeddingTableDisk, impl AsRef<[u32]>)],
    _: Option<PendingLookup<'a>>,
) -> PendingLookup<'a> {
    match lookups.first() {
        None => PendingLookup(std::marker::PhantomData),
        Some((table, _)) => match **table {},
    }
}

#[cfg(target_arch = "wasm32")]
impl PendingLookup<'_> {
    pub fn finish(self) -> io::Result<Vec<Vec<u8>>> {
        Ok(Vec::new())
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl EmbeddingTableDisk {
    pub async fn load<B: Backend>(
        num_rows: u32,
        row_size: usize,
        tree: &ParameterTree<'_, B>,
        files: &mut SharedFiles,
    ) -> Result<Self, EmbeddingTableDiskError<B>> {
        let region = tree.claim(RECORDS_TENSOR, &[num_rows, row_size as u32], DataType::U8)?;
        let file = files.open(&region.path).map_err(EmbeddingTableDiskError::Open)?;
        Ok(Self {
            file,
            range: region.range,
            num_rows,
            row_size,
        })
    }

    fn offset(
        &self,
        id: u32,
    ) -> u64 {
        assert!(id < self.num_rows, "n-gram id {id} out of range for a table with {} rows", self.num_rows);
        self.range.start + id as u64 * self.row_size as u64
    }
}

/// Reads only the rows `ahead` doesn't.
#[cfg(not(target_arch = "wasm32"))]
pub fn start_lookup<'a>(
    query: &[(&'a EmbeddingTableDisk, impl AsRef<[u32]>)],
    ahead: Option<PendingLookup<'a>>,
) -> PendingLookup<'a> {
    let PendingLookup {
        mut unique_index,
        mut reads,
        ..
    } = ahead.unwrap_or_default();
    let mut new_reads = Vec::new();
    let tables = query
        .iter()
        .map(|(table, ids)| {
            let unique_indices = ids
                .as_ref()
                .iter()
                .map(|&id| {
                    let next = unique_index.len();
                    let offset = table.offset(id);
                    *unique_index.entry((Arc::as_ptr(&table.file).addr(), offset)).or_insert_with(|| {
                        new_reads.push((table.file.clone(), offset, vec![0u8; table.row_size]));
                        next
                    })
                })
                .collect();
            TableLookup {
                table,
                unique_indices,
            }
        })
        .collect();
    reads.push(file::start_read_exact_at(new_reads));
    PendingLookup {
        tables,
        unique_index,
        reads,
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Default)]
pub struct PendingLookup<'a> {
    tables: Vec<TableLookup<'a>>,
    /// (file address, offset) to row index in `reads`.
    unique_index: HashMap<(usize, u64), usize>,
    reads: Vec<file::PendingRead>,
}

#[cfg(not(target_arch = "wasm32"))]
struct TableLookup<'a> {
    table: &'a EmbeddingTableDisk,
    /// Each id's row index in `PendingLookup::reads`.
    unique_indices: Vec<usize>,
}

#[cfg(not(target_arch = "wasm32"))]
impl PendingLookup<'_> {
    /// Returns each table's rows in id order.
    pub fn finish(self) -> io::Result<Vec<Vec<u8>>> {
        let mut unique_rows = Vec::new();
        for read in self.reads {
            unique_rows.extend(read.wait()?);
        }
        let outputs = self
            .tables
            .into_iter()
            .map(|lookup| {
                let mut rows = Vec::with_capacity(lookup.unique_indices.len() * lookup.table.row_size);
                for &index in &lookup.unique_indices {
                    rows.extend_from_slice(&unique_rows[index]);
                }
                rows
            })
            .collect();
        Ok(outputs)
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
#[path = "../../unit/encodable_block/embedding_table_disk_test.rs"]
mod tests;
