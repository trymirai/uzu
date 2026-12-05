use std::{panic::AssertUnwindSafe, path::PathBuf, sync::Arc};

use half::bf16;
use uzu_engine_macros::uzu_test;

use crate::{
    backends::cpu::Cpu,
    data_type::DataType,
    encodable_block::embedding_table_disk::{EmbeddingTableDisk, EmbeddingTableDiskError, SharedFiles, start_lookup},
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
    let path = std::env::temp_dir().join(format!("uzu-{name}-{}.safetensors", std::process::id()));
    let bytes = (0..NUM_ROWS).flat_map(row).collect::<Vec<u8>>();
    let header = serde_json::to_vec(&serde_json::json!({
        "ngram_embedding.weights": {"dtype": "BF16", "shape": [NUM_ROWS, ROW_DIM], "data_offsets": [0, bytes.len()]}
    }))
    .expect("safetensors header");
    std::fs::write(&path, [(header.len() as u64).to_le_bytes().as_slice(), &header, &bytes].concat())
        .expect("write safetensors");
    path
}

/// Loads the table and drops the loader, so what comes back only has the
/// duplicated descriptor to read from.
fn load_table(name: &str) -> (EmbeddingTableDisk, PathBuf) {
    let path = write_table(name);
    let context = create_context::<Cpu>();
    let runtime = tokio::runtime::Runtime::new().expect("tokio runtime");
    let table = runtime.block_on(async {
        let loader = ParameterLoader::<Cpu>::new(&path, &context).await.expect("parameter loader");
        let table = EmbeddingTableDisk::load(
            NUM_ROWS,
            ROW_DIM,
            DataType::BF16,
            &loader.tree().subtree("ngram_embedding"),
            &mut SharedFiles::default(),
        )
        .await
        .expect("load table");
        loader.assert_all_tensors_read().expect("claim marks the tensor as read");
        table
    });
    (table, path)
}

#[uzu_test]
fn load_shares_file_handles() {
    let path = write_table("ngram-table-shared");
    let context = create_context::<Cpu>();
    let runtime = tokio::runtime::Runtime::new().expect("tokio runtime");
    let (first, second, separate) = runtime.block_on(async {
        let loader = ParameterLoader::<Cpu>::new(&path, &context).await.expect("parameter loader");
        let tree = loader.tree().subtree("ngram_embedding");
        let load = async |files: &mut SharedFiles| {
            EmbeddingTableDisk::load(NUM_ROWS, ROW_DIM, DataType::BF16, &tree, files).await.expect("load table")
        };
        let mut files = SharedFiles::default();
        let first = load(&mut files).await;
        let second = load(&mut files).await;
        let separate = load(&mut SharedFiles::default()).await;
        (first, second, separate)
    });
    std::fs::remove_file(&path).expect("remove safetensors");

    assert!(Arc::ptr_eq(&first.file, &second.file), "tables loaded with the same `SharedFiles` share a handle");
    assert!(!Arc::ptr_eq(&first.file, &separate.file), "tables loaded with different `SharedFiles` don't");
}

fn lookup(query: &[(&EmbeddingTableDisk, impl AsRef<[u32]>)]) -> std::io::Result<Vec<Vec<u8>>> {
    start_lookup(query, None).finish()
}

#[uzu_test]
fn lookup_reads_rows_after_loader_and_file_are_gone() {
    let (table, path) = load_table("ngram-table");
    std::fs::remove_file(&path).expect("remove safetensors");

    let ids = [0, NUM_ROWS - 1, 5, 5, 17];
    let rows = lookup(&[(&table, ids)]).expect("lookup").pop().unwrap();
    assert_eq!(rows.len(), ids.len() * ROW_SIZE);
    for (&id, actual) in ids.iter().zip(rows.as_chunks::<ROW_SIZE>().0) {
        assert_eq!(actual, row(id).as_slice(), "row {id}");
    }
}

#[uzu_test]
fn lookup_keeps_lookups_in_order() {
    let (table, path) = load_table("ngram-table-many");
    std::fs::remove_file(&path).expect("remove safetensors");

    let lookups = [(&table, vec![9, 2, 9]), (&table, vec![]), (&table, vec![2, 30])];
    let rows = lookup(&lookups).expect("lookup");
    assert_eq!(rows.len(), lookups.len());
    for ((_, ids), rows) in lookups.iter().zip(&rows) {
        assert_eq!(*rows, ids.iter().flat_map(|&id| row(id)).collect::<Vec<_>>());
    }
}

#[uzu_test]
fn lookup_reuses_rows_read_ahead() {
    let (table, path) = load_table("ngram-table-ahead");
    std::fs::remove_file(&path).expect("remove safetensors");

    let lookups = [(&table, vec![9, 2, 9]), (&table, vec![2, 30])];
    let ahead = start_lookup(&[(&table, [30, 4, 9])], None);
    let rows = start_lookup(&lookups, Some(ahead)).finish().expect("lookup");
    assert_eq!(rows, lookup(&lookups).expect("lookup"));
}

#[uzu_test]
fn lookup_rejects_out_of_range_id() {
    let (table, path) = load_table("ngram-table-range");
    std::fs::remove_file(&path).expect("remove safetensors");

    let result = std::panic::catch_unwind(AssertUnwindSafe(|| lookup(&[(&table, [NUM_ROWS])])));
    assert!(result.is_err(), "id equal to the row count must not be read");
}

#[uzu_test]
fn load_rejects_wrong_shape_without_claiming() {
    let path = write_table("ngram-table-shape");
    let context = create_context::<Cpu>();
    let runtime = tokio::runtime::Runtime::new().expect("tokio runtime");
    runtime.block_on(async {
        let loader = ParameterLoader::<Cpu>::new(&path, &context).await.expect("parameter loader");
        let tree = loader.tree().subtree("ngram_embedding");
        let result =
            EmbeddingTableDisk::load(NUM_ROWS, ROW_DIM + 1, DataType::BF16, &tree, &mut SharedFiles::default()).await;
        assert!(matches!(
            result,
            Err(EmbeddingTableDiskError::ParameterLoaderError(ParameterLoaderError::InvalidTensor { .. }))
        ));
        assert!(
            matches!(loader.assert_all_tensors_read(), Err(ParameterLoaderError::UnreadTensors(_))),
            "a failed claim must leave the tensor unread"
        );
    });
    std::fs::remove_file(&path).expect("remove safetensors");
}

#[uzu_test]
fn quantized_lookup_appends_scales_and_zero_points() {
    let codes = (0..NUM_ROWS * 64).map(|index| index as u8).collect::<Vec<u8>>();
    let scales = (0..NUM_ROWS * 4).map(|index| (index * 7) as u8).collect::<Vec<u8>>();
    let zero_points = (0..NUM_ROWS).map(|index| (index * 3) as u8).collect::<Vec<u8>>();
    let spec = r#"{"type": "HybridSpec", "quantization_spec": {"type": "IntSpec", "bits": 4, "group_size": 64, "is_symmetric": false, "layout": "input_output"}, "adapter_spec": null, "incoherence_spec": {"type": "HadamardSpec", "block_size": 32, "processing_mode": "output"}}"#;
    let mut header = serde_json::json!({"__metadata__": {"ngram_embedding.spec": spec}});
    let mut data = Vec::new();
    for (name, dtype, columns, bytes) in
        [("weights", "U8", 64, &codes), ("scales", "BF16", 2, &scales), ("zero_points", "U8", 1, &zero_points)]
    {
        header[format!("ngram_embedding.quantized.{name}")] = serde_json::json!({"dtype": dtype, "shape": [NUM_ROWS, columns], "data_offsets": [data.len(), data.len() + bytes.len()]});
        data.extend_from_slice(bytes);
    }
    let header = serde_json::to_vec(&header).expect("safetensors header");
    let path = std::env::temp_dir().join(format!("uzu-ngram-table-quantized-{}.safetensors", std::process::id()));
    std::fs::write(&path, [(header.len() as u64).to_le_bytes().as_slice(), &header, &data].concat()).expect("write");
    let context = create_context::<Cpu>();
    let table = tokio::runtime::Runtime::new().expect("tokio runtime").block_on(async {
        let loader = ParameterLoader::<Cpu>::new(&path, &context).await.expect("parameter loader");
        let tree = loader.tree().subtree("ngram_embedding");
        EmbeddingTableDisk::load(NUM_ROWS, 128, DataType::BF16, &tree, &mut SharedFiles::default())
            .await
            .expect("load table")
    });
    std::fs::remove_file(&path).expect("remove safetensors");

    let ids = [5, NUM_ROWS - 1, 5];
    let rows = lookup(&[(&table, ids)]).expect("lookup").pop().unwrap();
    let block = |data: &[u8], bytes: usize| {
        ids.iter().flat_map(|&id| data[id as usize * bytes..][..bytes].to_vec()).collect::<Vec<u8>>()
    };
    assert_eq!(rows, [block(&codes, 64), block(&scales, 4), block(&zero_points, 1)].concat());
}
