use futures::executor::block_on;
use uzu_engine_macros::uzu_test;

use crate::{
    backends::common::{Backend, Context},
    config::{
        embedding::{AnyEmbeddingConfig, tied_embedding::TiedEmbeddingConfig, untied_embedding::UntiedEmbeddingConfig},
        weight_matrix::{
            AnyWeightMatrixSpec, Layout,
            full_precision_spec::FullPrecisionSpec,
            output_stack::{OutputStackPart, OutputStackSpec},
        },
    },
    data_type::DataType,
    encodable_block::{
        batch_topology::BatchTopology,
        embedding::{Embedding, EmbeddingError},
        embedding_table::EmbeddingTableError,
        linear::RowPositionsError,
        sampling::{Sampling, SamplingMethod},
    },
    safetensors::ParameterLoader,
    tests::helpers::{
        buffer_readback, buffer_to_vec, create_buffer_with_data, create_context, for_each_backend,
        submit_command_buffer,
    },
};

const VOCAB: u32 = 64;
const DIM: u32 = 32;

fn load<B: Backend>(
    context: &B::Context,
    input_rows: Option<&[u32]>,
    mapped: bool,
    output_rows: Option<&[u32]>,
) -> Result<Embedding<B>, EmbeddingError<B>> {
    // Each physical row has its row number in column zero.
    let weights: Vec<f32> = (0..VOCAB * DIM)
        .map(|i| {
            if i % DIM == 0 {
                (i / DIM) as f32
            } else {
                0.0
            }
        })
        .collect();
    let mut header = serde_json::json!({"__metadata__": {}});
    let mut data = Vec::new();
    let mut add_stack = |name: &str, layout: Layout, rows: Option<&[u32]>| {
        let part_rows = if output_rows.is_some() {
            VOCAB / 2
        } else {
            VOCAB
        };
        let mut parts = Vec::new();
        for (index, part) in weights.chunks_exact((part_rows * DIM) as usize).enumerate() {
            parts.push(OutputStackPart {
                rows: part_rows,
                spec: AnyWeightMatrixSpec::FullPrecisionSpec(FullPrecisionSpec {
                    ty: Default::default(),
                    layout: layout.clone(),
                }),
            });
            let start = data.len();
            data.extend_from_slice(bytemuck::cast_slice::<_, u8>(part));
            header[format!("{name}.parts.{index}.weights")] = serde_json::json!({
                "dtype":"F32", "shape":[part_rows, DIM], "data_offsets":[start, data.len()]
            });
        }
        let spec = OutputStackSpec {
            ty: Default::default(),
            parts: parts.into_boxed_slice(),
            has_row_positions: mapped,
        };
        header["__metadata__"][format!("{name}.spec")] = serde_json::to_string(&spec).unwrap().into();
        if let Some(rows) = rows {
            let start = data.len();
            data.extend_from_slice(bytemuck::cast_slice::<_, u8>(rows));
            header[format!("{name}.row_positions")] = serde_json::json!({
                "dtype":"U32", "shape":[rows.len()], "data_offsets":[start, data.len()]
            });
        }
    };
    let config = if let Some(rows) = output_rows {
        add_stack("input_embedding", Layout::InputOutput, input_rows);
        add_stack("output_embedding", Layout::OutputInput, Some(rows));
        AnyEmbeddingConfig::UntiedEmbeddingConfig(UntiedEmbeddingConfig {
            ty: Default::default(),
            input_scale: None,
            logit_scale: None,
            logit_soft_cap: None,
        })
    } else {
        add_stack("embedding", Layout::InputOutput, input_rows);
        AnyEmbeddingConfig::TiedEmbeddingConfig(TiedEmbeddingConfig {
            ty: Default::default(),
            input_scale: None,
            logit_scale: None,
            logit_soft_cap: None,
        })
    };
    let header = serde_json::to_vec(&header).unwrap();
    let path = std::env::temp_dir().join(format!("uzu-token-rows-{:016x}.safetensors", rand::random::<u64>()));
    std::fs::write(&path, [&(header.len() as u64).to_le_bytes()[..], &header, &data].concat()).unwrap();
    let loader = block_on(ParameterLoader::<B>::new(&path, context)).unwrap();
    std::fs::remove_file(path).unwrap();
    let (embedding, _) = block_on(Embedding::new(VOCAB, DIM, DataType::F32, &config, &loader.tree(), context))?;
    loader.assert_all_tensors_read()?;
    Ok(embedding)
}

fn check_order<B: Backend>(tied: bool) {
    let context = create_context::<B>();
    let rows: Vec<u32> = (0..VOCAB).map(|id| (id + 21) % VOCAB).collect();
    let input_rows: Vec<u32> = if tied {
        rows.clone()
    } else {
        (0..VOCAB).rev().collect()
    };
    let embedding = load::<B>(&context, Some(&input_rows), true, (!tied).then_some(&rows)).unwrap();
    let mut cb = context.create_command_buffer(None, None).unwrap();
    let ids = create_buffer_with_data::<B, _>(&context, &[63u32, 44, u32::MAX]);
    let lookup = embedding.encode_lookup(&ids, 3, &mut cb).unwrap();
    let mut hidden = vec![0.0f32; 2 * DIM as usize];
    hidden[0] = 1.0;
    hidden[DIM as usize] = -1.0;
    let input = create_buffer_with_data::<B, _>(&context, &hidden);
    let none = None::<&B::GlobalGpuBuffer>;
    let full = embedding.encode_readout(&input, 2, VOCAB, none, true, &mut cb).unwrap();
    let prefix = embedding.encode_readout(&input, 2, 5, none, false, &mut cb).unwrap();
    let candidates = [63u32, 0, 0, 42, 12, 61, 43, 3];
    let indices = create_buffer_with_data::<B, _>(&context, &candidates);
    let gather = embedding.encode_readout(&input, 2, 4, Some(&indices), false, &mut cb).unwrap();

    let sample = Sampling::<B>::new(&context, VOCAB, DataType::F32).unwrap();
    // All scores tie. Packed row zero belongs to token 43, while the official tie-break selects token zero.
    let zeros = create_buffer_with_data::<B, _>(&context, &[0.0f32; DIM as usize]);
    let ties = embedding.encode_readout(&zeros, 1, VOCAB, none, true, &mut cb).unwrap();
    let tied_winner = sample
        .encode(&ties, none, none, none, none, &BatchTopology::flat(1), (0..1).into(), &SamplingMethod::Greedy, &mut cb)
        .unwrap();
    let topology = BatchTopology::flat(2);
    // Only allow official tokens 0 and 1 in each row. Their packed rows are 21 and 22.
    let mask = create_buffer_with_data::<B, _>(&context, &[3u32, 0, 3, 0]);
    let masked = sample
        .encode(&full, none, Some(&mask), none, none, &topology, (0..2).into(), &SamplingMethod::Greedy, &mut cb)
        .unwrap();
    // With top-k = 1, penalizing the max positive logit moves the winner from token 42 to 41.
    let seeds = create_buffer_with_data::<B, _>(&context, &[1u64]);
    let ring = create_buffer_with_data::<B, _>(&context, &[0u32, 0, 0]);
    let history = create_buffer_with_data::<B, _>(&context, &[42u32]);
    let method = SamplingMethod::Stochastic {
        top_k: Some(1),
        top_p: None,
        temperature: None,
        min_p: None,
        repetition_penalty: Some(2.0),
        suffix_repetition_length: Some(1),
    };
    let penalized = sample
        .encode(
            &full,
            Some(&seeds),
            none,
            Some(&ring),
            Some(&history),
            &BatchTopology::flat(1),
            (0..1).into(),
            &method,
            &mut cb,
        )
        .unwrap();
    submit_command_buffer(cb);

    let read = |buf: &B::ScratchBuffer| buffer_to_vec::<B, f32>(&context, &buffer_readback::<B>(&context, buf));
    let mut expected = vec![0.0; 3 * DIM as usize];
    expected[0] = input_rows[63] as f32;
    expected[DIM as usize] = input_rows[44] as f32;
    assert_eq!(read(&lookup), expected);
    let expected: Vec<_> =
        [1.0, -1.0].into_iter().flat_map(|sign| rows.iter().map(move |&row| sign * row as f32)).collect();
    assert_eq!(read(&full), expected);
    assert_eq!(read(&prefix), [&expected[..5], &expected[VOCAB as usize..VOCAB as usize + 5]].concat());
    assert_eq!(
        read(&gather),
        candidates
            .iter()
            .enumerate()
            .map(|(i, &id)| expected[i / 4 * VOCAB as usize + id as usize])
            .collect::<Vec<_>>()
    );
    assert_eq!(buffer_to_vec::<B, u32>(&context, &tied_winner), [0]);
    assert_eq!(buffer_to_vec::<B, u32>(&context, &masked), [1, 0]);
    assert_eq!(buffer_to_vec::<B, u32>(&context, &penalized), [41]);
}

#[uzu_test]
fn embedding_vocabulary_order() {
    for tied in [true, false] {
        for_each_backend!(|B| check_order::<B>(tied));
    }
}

#[uzu_test]
fn embedding_vocabulary_rejects_invalid_row_positions() {
    use crate::backends::cpu::Cpu;
    let context = create_context::<Cpu>();
    let identity: Vec<_> = (0..VOCAB).collect();
    assert!(matches!(
        load::<Cpu>(&context, Some(&identity), false, None),
        Err(EmbeddingError::ParameterError(crate::safetensors::ParameterLoaderError::UnreadTensors(_)))
    ));
    for invalid in [0, VOCAB, u32::MAX] {
        let mut rows: Vec<_> = (0..VOCAB).collect();
        rows[1] = invalid;
        assert!(matches!(
            load::<Cpu>(&context, Some(&rows), true, None),
            Err(EmbeddingError::EmbeddingTable(EmbeddingTableError::RowPositions(
                RowPositionsError::InvalidPermutation
            )))
        ));
    }
    for invalid in [None, Some(&[0][..])] {
        assert!(matches!(
            load::<Cpu>(&context, invalid, true, None),
            Err(EmbeddingError::EmbeddingTable(EmbeddingTableError::RowPositions(RowPositionsError::Parameter(_))))
        ));
    }
}
