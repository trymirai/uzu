use futures::executor::block_on;
use half::bf16;
use serde_json::json;
use uzu_engine_macros::uzu_test;

use super::InputTableDisk;
use crate::{
    backends::common::{Backend, CommandBufferEncoding, Context},
    data_type::DataType,
    encodable_block::embedding_table::EmbeddingTable,
    safetensors::ParameterLoader,
    tests::helpers::{
        buffer_readback, buffer_to_vec, create_buffer_with_data, create_context, for_each_backend,
        submit_command_buffer,
    },
};

const VOCAB: usize = 37;
const DIM: usize = 192;
const GROUPS: usize = DIM / 64;

fn check<B: Backend>(bits: usize) {
    let context = create_context::<B>();
    let bytes = |len: usize, seed: usize| (0..len).map(|i| (i * 151 + i / 7 * 13 + seed) as u8).collect::<Vec<_>>();
    let codes = [VOCAB, DIM * bits / 8];
    let zero_points = [VOCAB, (GROUPS * bits).div_ceil(8)];
    let scales: Vec<bf16> = (0..VOCAB * GROUPS).map(|i| bf16::from_f32(1.0 + i as f32 / 64.0)).collect();
    let mut data = Vec::new();
    let mut add = |shape: [usize; 2], dtype: &str, tensor: &[u8]| {
        let start = data.len();
        data.extend_from_slice(tensor);
        json!({ "dtype": dtype, "shape": shape, "data_offsets": [start, data.len()] })
    };
    let spec = json!({
        "type": "IntSpec", "bits": bits, "group_size": 64, "is_symmetric": false, "layout": "input_output",
    });
    let header = json!({
        "__metadata__": { "spec": spec.to_string() },
        "weights": add(codes, "U8", &bytes(codes[0] * codes[1], 5)),
        "scales": add([VOCAB, GROUPS], "BF16", bytemuck::cast_slice(&scales)),
        "zero_points": add(zero_points, "U8", &bytes(zero_points[0] * zero_points[1], 91)),
    });
    let header = serde_json::to_vec(&header).unwrap();
    let path = std::env::temp_dir().join(format!("uzu-input-table-{:016x}.safetensors", rand::random::<u64>()));
    std::fs::write(&path, [&(header.len() as u64).to_le_bytes()[..], &header, &data].concat()).unwrap();
    let loader = block_on(ParameterLoader::<B>::new(&path, &*context)).unwrap();
    std::fs::remove_file(path).unwrap();

    let (vocab, dim, tree) = (VOCAB as u32, DIM as u32, loader.tree());
    let memory = block_on(EmbeddingTable::load(vocab, dim, DataType::BF16, &tree, &context)).unwrap();
    let disk = InputTableDisk::load(vocab, dim, DataType::BF16, &tree, &context).unwrap().unwrap();

    let token_ids = [36u32, 0, 17, 17, 5];
    let rows = token_ids.len() as u32;
    let mut command_buffer = context.create_command_buffer(None, None).unwrap();
    let ids = create_buffer_with_data::<B, _>(&context, &token_ids);
    let mut allocate = || command_buffer.allocate_scratch_for_shape(&[rows, dim], DataType::BF16).unwrap();
    let (mut expected, mut actual) = (allocate(), allocate());
    memory.encode_lookup(&ids, &mut expected, rows, 1.5, &mut command_buffer).unwrap();
    let pending = disk.encode_lookup(&mut actual, rows, 1.5, &mut command_buffer).unwrap();
    disk.read_rows(pending, &token_ids).unwrap();
    submit_command_buffer(command_buffer);

    let read = |buffer| buffer_to_vec::<B, bf16>(&context, &buffer_readback::<B>(&context, buffer));
    let expected = read(&expected);
    assert!(expected.iter().any(|value| *value != bf16::ZERO));
    assert_eq!(read(&actual), expected, "{bits} bits");
}

#[uzu_test]
fn disk_rows_match_the_table_in_memory() {
    for bits in [4, 8] {
        for_each_backend!(|B| check::<B>(bits));
    }
}
