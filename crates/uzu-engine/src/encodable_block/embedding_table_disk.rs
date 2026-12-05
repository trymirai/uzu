use std::io;
#[cfg(not(target_arch = "wasm32"))]
use std::{
    collections::HashMap,
    path::{Path, PathBuf},
    sync::Arc,
};

use thiserror::Error;

#[cfg(not(target_arch = "wasm32"))]
use crate::{
    backends::common::kernel::matmul::{QuantParams, QuantParamsLayout},
    config::weight_matrix::{
        AnyWeightMatrixSpec,
        hybrid_spec::{AnyIncoherenceProcessorSpec, HadamardSpec, HybridSpec, IncoherenceProcessingMode},
    },
    utils::{
        file::{self, open_random_access, read_exact_at},
        size_for_shape::size_for_shape,
    },
};
use crate::{
    backends::{
        Backend,
        common::gpu_types::{quantization::QuantizationMode, quantization_method::QuantizationMethod},
    },
    data_type::DataType,
    safetensors::{ParameterLoaderError, ParameterTree},
};

/// Like [`EmbeddingTable`](super::embedding_table::EmbeddingTable), but stored on disk.
///
/// Used in ngram embeddings (e.g., Qwen3.8-Flash-Next's has a ~100GB table)
#[cfg(not(target_arch = "wasm32"))]
pub struct EmbeddingTableDisk {
    file: Arc<std::fs::File>,
    range: std::range::Range<u64>,
    num_rows: u32,
    row_size: usize,
    quantized: Option<QuantizedRows>,
}

/// Lookup settings of a quantized table, and its scales and zero points or biases, kept in memory.
#[cfg_attr(target_arch = "wasm32", expect(dead_code))]
pub struct QuantizedRows {
    pub mode: QuantizationMode,
    pub group_size: u32,
    pub method: QuantizationMethod,
    pub hadamard_size: u32,
    pub code_bytes: usize,
    pub scale_bytes: usize,
    pub correction_bytes: usize,
    scales: Box<[u8]>,
    corrections: Box<[u8]>,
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
    #[error("Unsupported on-disk embedding table: {0}")]
    UnsupportedConfiguration(String),
}

#[cfg(target_arch = "wasm32")]
impl EmbeddingTableDisk {
    pub async fn load<B: Backend>(
        _: u32,
        _: u32,
        _: DataType,
        _: &ParameterTree<'_, B>,
        _: &mut SharedFiles,
    ) -> Result<Self, EmbeddingTableDiskError<B>> {
        Err(EmbeddingTableDiskError::UnsupportedPlatform)
    }

    pub fn quantized(&self) -> Option<&QuantizedRows> {
        match *self {}
    }
}

#[cfg(target_arch = "wasm32")]
pub struct PendingLookup<'a>(std::marker::PhantomData<&'a EmbeddingTableDisk>);

#[cfg(target_arch = "wasm32")]
pub fn start_lookup<'a>(lookups: &[(&'a EmbeddingTableDisk, impl AsRef<[u32]>)]) -> PendingLookup<'a> {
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
        row_dim: u32,
        data_type: DataType,
        subtree: &ParameterTree<'_, B>,
        files: &mut SharedFiles,
    ) -> Result<Self, EmbeddingTableDiskError<B>> {
        let hybrid_tree = subtree.subtree("quantized");
        let quantized_spec = match subtree.metadata::<AnyWeightMatrixSpec>("spec") {
            Ok(AnyWeightMatrixSpec::HybridSpec(HybridSpec {
                quantization_spec,
                incoherence_spec:
                    Some(AnyIncoherenceProcessorSpec::HadamardSpec(HadamardSpec {
                        block_size,
                        processing_mode: IncoherenceProcessingMode::Output,
                        ..
                    })),
                ..
            })) => Some((*quantization_spec, block_size, &hybrid_tree)),
            Ok(spec @ (AnyWeightMatrixSpec::IntSpec(_) | AnyWeightMatrixSpec::MLXSpec(_))) => Some((spec, 0, subtree)),
            _ => None,
        };
        if let Some((quantization_spec, block_size, quantized)) = quantized_spec {
            let (bits, group_size, method) = match &quantization_spec {
                AnyWeightMatrixSpec::IntSpec(spec) if spec.is_symmetric => {
                    (spec.bits, spec.group_size, QuantizationMethod::ScaleSymmetric)
                },
                AnyWeightMatrixSpec::IntSpec(spec) => (spec.bits, spec.group_size, QuantizationMethod::ScaleZeroPoint),
                AnyWeightMatrixSpec::MLXSpec(spec) => (spec.bits, spec.group_size, QuantizationMethod::ScaleBias),
                spec => return Err(EmbeddingTableDiskError::UnsupportedConfiguration(format!("{spec:?}"))),
            };
            let mode = QuantizationMode::from_unsigned_bits(bits)
                .ok_or_else(|| EmbeddingTableDiskError::UnsupportedConfiguration(format!("{bits} bits")))?;
            let codes = [num_rows, row_dim / mode.packing_divisor()];
            let region = quantized.claim("weights", &codes, mode.storage_type())?;
            let file = files.open(&region.path).map_err(EmbeddingTableDiskError::Open)?;
            let read = |name: &str, shape: [u32; 2], data_type| {
                let region = quantized.claim(name, &shape, data_type)?;
                let mut data = vec![0; size_for_shape(&shape, data_type)].into_boxed_slice();
                read_exact_at(vec![(&*file, region.range.start, &mut data)]).map_err(EmbeddingTableDiskError::Open)?;
                Ok::<_, EmbeddingTableDiskError<B>>(data)
            };
            let params = QuantParams::new(QuantParamsLayout::OutputGroup, num_rows, row_dim.div_ceil(group_size));
            let scales = read("scales", params.scale_shape(), data_type)?;
            let corrections = match method {
                QuantizationMethod::ScaleSymmetric => Box::default(),
                QuantizationMethod::ScaleBias => read("biases", params.scale_shape(), data_type)?,
                QuantizationMethod::ScaleZeroPoint => {
                    read("zero_points", params.zero_point_shape(mode), mode.storage_type())?
                },
            };
            let (scale_bytes, correction_bytes) =
                (scales.len() / num_rows as usize, corrections.len() / num_rows as usize);
            let code_bytes = size_for_shape(&codes[1..], mode.storage_type());
            let quantized = QuantizedRows {
                mode,
                group_size,
                method,
                hadamard_size: block_size,
                code_bytes,
                scale_bytes,
                correction_bytes,
                scales,
                corrections,
            };
            return Ok(Self {
                file,
                range: region.range,
                num_rows,
                row_size: code_bytes,
                quantized: Some(quantized),
            });
        }
        let region = subtree.claim("weights", &[num_rows, row_dim], data_type)?;
        let file = files.open(&region.path).map_err(EmbeddingTableDiskError::Open)?;

        Ok(Self {
            file,
            range: region.range,
            num_rows,
            row_size: size_for_shape(&[1, row_dim], data_type),
            quantized: None,
        })
    }

    pub fn quantized(&self) -> Option<&QuantizedRows> {
        self.quantized.as_ref()
    }

    fn offset(
        &self,
        id: u32,
    ) -> u64 {
        assert!(id < self.num_rows, "n-gram id {id} out of range for a table with {} rows", self.num_rows);
        self.range.start + id as u64 * self.row_size as u64
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub fn start_lookup<'a>(query: &[(&'a EmbeddingTableDisk, impl AsRef<[u32]>)]) -> PendingLookup<'a> {
    let mut reads = Vec::new();
    let tables = query
        .iter()
        .map(|(table, ids)| {
            let first_read = reads.len();
            let mut unique_index = HashMap::new();
            let unique_indices = ids
                .as_ref()
                .iter()
                .map(|&id| {
                    *unique_index.entry(id).or_insert_with(|| {
                        reads.push((table.file.clone(), table.offset(id), vec![0u8; table.row_size]));
                        reads.len() - 1 - first_read
                    })
                })
                .collect();
            TableLookup {
                table,
                ids: ids.as_ref().to_vec(),
                unique_indices,
                unique_count: reads.len() - first_read,
            }
        })
        .collect();
    PendingLookup {
        tables,
        read: file::start_read_exact_at(reads),
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub struct PendingLookup<'a> {
    tables: Vec<TableLookup<'a>>,
    read: file::PendingRead,
}

#[cfg(not(target_arch = "wasm32"))]
struct TableLookup<'a> {
    table: &'a EmbeddingTableDisk,
    ids: Vec<u32>,
    /// Each id's index among the table's distinct ids, whose rows are read in that order.
    unique_indices: Vec<usize>,
    unique_count: usize,
}

#[cfg(not(target_arch = "wasm32"))]
impl PendingLookup<'_> {
    /// Returns each table's rows in id order, followed by the ids' scales and corrections for quantized tables.
    pub fn finish(self) -> io::Result<Vec<Vec<u8>>> {
        let mut unique_rows = self.read.wait()?.into_iter();
        let outputs = self
            .tables
            .into_iter()
            .map(|lookup| {
                let table = lookup.table;
                let unique_rows = unique_rows.by_ref().take(lookup.unique_count).collect::<Vec<_>>();
                let mut rows = Vec::with_capacity(lookup.ids.len() * table.row_size);
                for &index in &lookup.unique_indices {
                    rows.extend_from_slice(&unique_rows[index]);
                }
                if let Some(quantized) = &table.quantized {
                    for (resident, bytes) in [
                        (&quantized.scales, quantized.scale_bytes),
                        (&quantized.corrections, quantized.correction_bytes),
                    ] {
                        rows.extend(lookup.ids.iter().flat_map(|&id| &resident[id as usize * bytes..][..bytes]));
                    }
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
