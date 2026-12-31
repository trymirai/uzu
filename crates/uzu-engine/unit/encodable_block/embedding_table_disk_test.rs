use std::{
    env, fs, io,
    panic::{self, AssertUnwindSafe},
    path::PathBuf,
    process,
};

use half::bf16;
use tokio::runtime::Runtime;
use uzu_engine_macros::uzu_test;

use crate::{
    backends::cpu::Cpu,
    data_type::DataType,
    encodable_block::embedding_table_disk::EmbeddingTableDisk,
    safetensors::{ParameterLoader, ParameterLoaderError},
    tests::helpers::create_context,
};

const NUM_ROWS: u32 = 37;
const ROW_DIM: u32 = 6;
const ROW_SIZE: usize = ROW_DIM as usize * 2;

/// Row `index` holds `index * 100 + column` so any misread is attributable.
fn row(index: u32) -> Vec<u8> {
    (0..ROW_DIM).flat_map(|column| bf16::from_f32((index * 100 + column) as f32).to_le_bytes()).collect()
}

fn write_table(name: &str) -> PathBuf {
    let path = env::temp_dir().join(format!("uzu-{name}-{}.safetensors", process::id()));
    let bytes = (0..NUM_ROWS).flat_map(row).collect::<Vec<u8>>();
    let header = serde_json::to_vec(&serde_json::json!({
        "ngram_embedding.records": {"dtype": "U8", "shape": [NUM_ROWS, ROW_SIZE], "data_offsets": [0, bytes.len()]}
    }))
    .expect("safetensors header");
    fs::write(&path, [(header.len() as u64).to_le_bytes().as_slice(), &header, &bytes].concat())
        .expect("write safetensors");
    path
}

/// Loads the table and drops the loader, so what comes back only has the
/// shared file handle to read from.
fn load_table(name: &str) -> (EmbeddingTableDisk, PathBuf) {
    let path = write_table(name);
    let context = create_context::<Cpu>();
    let runtime = Runtime::new().expect("tokio runtime");
    let table = runtime.block_on(async {
        let loader = ParameterLoader::<Cpu>::new(&path, &context).await.expect("parameter loader");
        let table = EmbeddingTableDisk::load(
            "records",
            [NUM_ROWS, ROW_SIZE as u32],
            DataType::U8,
            &loader.tree().subtree("ngram_embedding"),
        )
        .expect("load table");
        loader.assert_all_tensors_read().expect("claim marks the tensor as read");
        table
    });
    (table, path)
}

fn lookup(
    table: &EmbeddingTableDisk,
    ids: &[u32],
) -> io::Result<Vec<u8>> {
    table.start_lookup(ids, None).finish()
}

#[uzu_test]
fn lookup_reads_rows_after_loader_and_file_are_gone() {
    let (table, path) = load_table("ngram-table");
    fs::remove_file(&path).expect("remove safetensors");

    let ids = [0, NUM_ROWS - 1, 5, 5, 17];
    let rows = lookup(&table, &ids).expect("lookup");
    assert_eq!(rows.len(), ids.len() * ROW_SIZE);
    for (&id, actual) in ids.iter().zip(rows.as_chunks::<ROW_SIZE>().0) {
        assert_eq!(actual, row(id).as_slice(), "row {id}");
    }
}

#[uzu_test]
fn lookup_handles_empty_ids() {
    let (table, path) = load_table("ngram-table-empty");
    fs::remove_file(&path).expect("remove safetensors");

    assert!(lookup(&table, &[]).expect("lookup").is_empty());
}

#[uzu_test]
fn lookup_reuses_rows_read_ahead() {
    let (table, path) = load_table("ngram-table-ahead");
    fs::remove_file(&path).expect("remove safetensors");

    let ids = [9, 2, 9, 30];
    let ahead = table.start_lookup(&[30, 4, 9], None);
    let rows = table.start_lookup(&ids, Some(ahead)).finish().expect("lookup");
    assert_eq!(rows, lookup(&table, &ids).expect("lookup"));
}

#[uzu_test]
fn lookup_rejects_out_of_range_id() {
    let (table, path) = load_table("ngram-table-range");
    fs::remove_file(&path).expect("remove safetensors");

    let result = panic::catch_unwind(AssertUnwindSafe(|| lookup(&table, &[NUM_ROWS])));
    assert!(result.is_err(), "id equal to the row count must not be read");
}

#[uzu_test]
fn load_rejects_wrong_shape_without_claiming() {
    let path = write_table("ngram-table-shape");
    let context = create_context::<Cpu>();
    let runtime = Runtime::new().expect("tokio runtime");
    runtime.block_on(async {
        let loader = ParameterLoader::<Cpu>::new(&path, &context).await.expect("parameter loader");
        let tree = loader.tree().subtree("ngram_embedding");
        let result = EmbeddingTableDisk::load("records", [NUM_ROWS, ROW_SIZE as u32 + 1], DataType::U8, &tree);
        assert!(matches!(result, Err(ParameterLoaderError::InvalidTensor { .. })));
        assert!(
            matches!(loader.assert_all_tensors_read(), Err(ParameterLoaderError::UnreadTensors(_))),
            "a failed claim must leave the tensor unread"
        );
    });
    fs::remove_file(&path).expect("remove safetensors");
}
