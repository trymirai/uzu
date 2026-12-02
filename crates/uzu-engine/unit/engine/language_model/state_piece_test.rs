use std::io::{Cursor, Read};

use uzu_engine_macros::uzu_test;

use super::{
    StateError, StatePiece, StatePieceHeader,
    piece::{Block, Position, Rows},
};
use crate::{
    backends::{Backend, cpu::Cpu},
    engine::{
        Engine,
        language_model::{LanguageModel, state::LanguageModelState, stream::LanguageModelInput},
    },
    tests::{helpers::for_each_non_cpu_backend, path::get_test_model_path},
};

fn sample(
    start: u32,
    end: u32,
) -> StatePiece {
    let history = (0..end).map(u64::from).collect::<Vec<_>>();
    let rows = Rows {
        stride: 1,
        window: Some(4),
        divisor: 1,
    };
    StatePiece {
        header: StatePieceHeader {
            layout: [7; 32],
            base: Position::new(start, &history[..start as usize], &[]),
            end: Position::new(end, &history, &[]),
        },
        seed: end as u64,
        capacity: Some(128),
        tokens: history[start as usize..].to_vec(),
        images: vec![],
        blocks: vec![
            Block {
                rows: Some(rows),
                data: rows.range(start, end).map(|i| i as u8).collect(),
            },
            Block {
                rows: None,
                data: vec![end as u8; 3],
            },
        ],
    }
}

#[uzu_test]
fn state_piece_format_and_chain() {
    let prefix = sample(0, 3);
    let suffix = sample(3, 6);
    let bytes = suffix.to_bytes().unwrap();
    assert_eq!(&bytes[..4], b"uzs\x01");
    assert!(suffix.write_to(&mut [0; 4][..]).is_err());
    let mut reader = Cursor::new(&bytes);
    let header = StatePieceHeader::read_from(&mut reader).unwrap();
    assert!(header.follows(prefix.header()));
    assert_eq!(reader.position(), 140);
    assert_eq!(header.read_body(&mut reader).unwrap().to_bytes().unwrap(), bytes);
    let joined = prefix.join(StatePiece::read_from(Cursor::new(&bytes)).unwrap()).unwrap();
    assert_eq!(joined.to_bytes().unwrap(), sample(0, 6).to_bytes().unwrap());
    let joined = joined.join(sample(6, 15)).unwrap().join(sample(15, 15)).unwrap();
    assert_eq!(joined.to_bytes().unwrap(), sample(0, 15).to_bytes().unwrap());
    assert!(joined.join(sample(2, 8)).is_err());

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("state");
    suffix.save(&path).unwrap();
    assert_eq!(StatePiece::load(&path).unwrap().to_bytes().unwrap(), bytes);

    let mut concatenated = Cursor::new([bytes.as_slice(), bytes.as_slice()].concat());
    for _ in 0..2 {
        assert_eq!(StatePiece::read_from(&mut concatenated).unwrap().to_bytes().unwrap(), bytes);
    }
    assert_eq!(concatenated.read(&mut [0]).unwrap(), 0);
    assert!(StatePiece::from_bytes(&concatenated.into_inner()).is_err());
    for length in [0, 2, 3, 4, bytes.len() - 1] {
        assert!(StatePiece::from_bytes(&bytes[..length]).is_err());
    }
    assert!(StatePieceHeader::read_from(&b"uzu\x01"[..]).unwrap_err().to_string().contains("magic"));
    assert!(StatePieceHeader::read_from(&b"uzs\x02"[..]).unwrap_err().to_string().contains("version 2"));
}

fn digest(piece: &StatePiece) -> blake3::Hash {
    blake3::hash(&piece.to_bytes().unwrap())
}

async fn advance<B: Backend>(
    model: &LanguageModel<B>,
    state: &mut LanguageModelState<B>,
    tokens: &[u64],
) -> u64
where
    crate::engine::language_model::stream::LanguageModelStreamError<B>: std::fmt::Debug,
{
    let mut stream =
        model.stream(&[LanguageModelInput::Tokens(tokens)], state, model.default_stream_options()).unwrap();
    let token = stream.generate().await.unwrap().unwrap();
    stream.close().await.unwrap();
    token
}

async fn round_trip<B: Backend>()
where
    crate::engine::language_model::EngineLoadLanguageModelError<B>: std::fmt::Debug,
    crate::engine::language_model::stream::LanguageModelStreamError<B>: std::fmt::Debug,
{
    let model = Engine::<B>::new().await.unwrap().load_language_model(&get_test_model_path()).await.unwrap();
    let mut state = model.create_empty_state(Some(128), 1234).unwrap();
    let empty = state.capture().await.unwrap();
    if let Some(capacity) = model.max_context_length().and_then(|limit| limit.checked_add(1)) {
        let Err(super::LanguageModelCreateEmptyStateError::InvalidCapacity(reason)) =
            model.create_empty_state(Some(capacity), 1234)
        else {
            panic!("expected state creation to reject capacity {capacity}");
        };
        let mut oversized = empty.clone();
        oversized.capacity = Some(capacity);
        let Err(StateError::Format(error)) = model.restore_state(&oversized).await else {
            panic!("expected restore to reject capacity {capacity}");
        };
        assert_eq!(error.kind(), std::io::ErrorKind::InvalidData);
        assert_eq!(error.to_string(), reason);
    }
    let mut restored_empty = model.restore_state(&empty).await.unwrap();
    assert_eq!(digest(&restored_empty.capture().await.unwrap()), digest(&empty));

    advance(&model, &mut state, &[1, 2, 3]).await;
    let first = state.capture().await.unwrap();
    let first_header = first.header().clone();
    let mut branch = model.restore_state(&first).await.unwrap();
    advance(&model, &mut branch, &[10, 11]).await;
    advance(&model, &mut state, &[4, 5]).await;
    let delta = state.capture_since(&first_header).await.unwrap();
    assert!(matches!(branch.capture_since(delta.header()).await, Err(StateError::NotPrefix)));
    model.check_state_compatibility(delta.header()).unwrap();
    let mut other_layout = delta.header().clone();
    other_layout.layout[0] ^= 1;
    assert!(matches!(model.check_state_compatibility(&other_layout), Err(StateError::Incompatible)));
    assert!(model.restore_state(&delta).await.is_err());
    let mut chain = model.restore_state_chain(&[&first, &delta]).await.unwrap();
    let joined = first.join(StatePiece::from_bytes(&delta.to_bytes().unwrap()).unwrap()).unwrap();
    assert_eq!(digest(&state.capture().await.unwrap()), digest(&joined));
    let mut restored = model.restore_state(&joined).await.unwrap();
    assert_eq!(restored.tokens(), state.tokens());
    assert_eq!(digest(&chain.capture().await.unwrap()), digest(&joined));
    assert_eq!(advance(&model, &mut state, &[6, 7]).await, advance(&model, &mut restored, &[6, 7]).await);
    assert_eq!(digest(&restored.capture().await.unwrap()), digest(&state.capture().await.unwrap()));
}

#[uzu_test]
#[ignore]
fn state_piece_cpu_continuation() {
    tokio::runtime::Runtime::new().unwrap().block_on(round_trip::<Cpu>());
}

#[uzu_test]
#[ignore]
fn state_piece_gpu_continuation() {
    let runtime = tokio::runtime::Runtime::new().unwrap();
    for_each_non_cpu_backend!(|B| runtime.block_on(round_trip::<B>()));
}

#[uzu_test]
#[ignore]
fn state_piece_cpu_gpu_layout() {
    let path = get_test_model_path();
    let runtime = tokio::runtime::Runtime::new().unwrap();
    runtime.block_on(async {
        let cpu = Engine::<Cpu>::new().await.unwrap().load_language_model(&path).await.unwrap();
        let mut state = cpu.create_empty_state(Some(128), 1234).unwrap();
        advance(&cpu, &mut state, &[1, 2, 3]).await;
        let prefix = state.capture().await.unwrap();
        for_each_non_cpu_backend!(|B| {
            let gpu = Engine::<B>::new().await.unwrap().load_language_model(&path).await.unwrap();
            let mut gpu_state = gpu.restore_state(&prefix).await.unwrap();
            assert_eq!(digest(&gpu_state.capture().await.unwrap()), digest(&prefix));
            advance(&gpu, &mut gpu_state, &[4, 5]).await;
            let suffix = gpu_state.capture_since(prefix.header()).await.unwrap();
            let mut restored = cpu.restore_state_chain(&[&prefix, &suffix]).await.unwrap();
            assert_eq!(digest(&restored.capture().await.unwrap()), digest(&gpu_state.capture().await.unwrap()));
        });
    });
}

#[cfg(unix)]
#[uzu_test]
#[ignore]
fn state_piece_checkpoint_layout_compatibility() {
    use std::{
        fs,
        io::{Seek, SeekFrom, Write},
        os::unix::fs::symlink,
    };

    use serde_json::Value;

    let original = get_test_model_path();
    let variant = tempfile::tempdir().unwrap();
    let dir = variant.path();
    for entry in fs::read_dir(&original).unwrap() {
        let entry = entry.unwrap();
        if !matches!(entry.file_name().to_str(), Some("config.json" | "tokenizer.json" | "model.safetensors")) {
            symlink(entry.path(), dir.join(entry.file_name())).unwrap();
        }
    }

    let mut config: Value = serde_json::from_slice(&fs::read(original.join("config.json")).unwrap()).unwrap();
    let layers = &mut config["decoder_config"]["transformer_config"]["layer_configs"];
    let attention = layers
        .as_array()
        .unwrap()
        .iter()
        .position(|layer| {
            layer["kv_source_layer_index"].is_null() && layer["mixer"]["body_config"]["type"] == "AttentionConfig"
        })
        .expect("test checkpoint needs an owned attention cache");
    layers[attention]["mixer"]["body_config"]["scale"] = serde_json::json!(0.375);
    config["generation_config"]["temperature"] = serde_json::json!(0.375);
    fs::write(dir.join("config.json"), serde_json::to_vec(&config).unwrap()).unwrap();
    let mut tokenizer = fs::read(original.join("tokenizer.json")).unwrap();
    tokenizer.push(b'\n');
    fs::write(dir.join("tokenizer.json"), tokenizer).unwrap();

    let mut weights =
        fs::File::options().read(true).write(true).create_new(true).open(dir.join("model.safetensors")).unwrap();
    std::io::copy(&mut fs::File::open(original.join("model.safetensors")).unwrap(), &mut weights).unwrap();
    weights.rewind().unwrap();
    let mut length = [0; 8];
    weights.read_exact(&mut length).unwrap();
    let length = u64::from_le_bytes(length);
    let header: Value = serde_json::from_reader((&mut weights).take(length)).unwrap();
    let offset = header
        .as_object()
        .unwrap()
        .values()
        .find_map(|tensor| {
            let offsets = tensor.get("data_offsets")?.as_array()?;
            (matches!(tensor["dtype"].as_str(), Some("F32" | "BF16" | "F16")) && offsets[0] != offsets[1])
                .then(|| offsets[0].as_u64().unwrap())
        })
        .unwrap();
    weights.seek(SeekFrom::Start(8 + length + offset)).unwrap();
    let mut byte = [0];
    weights.read_exact(&mut byte).unwrap();
    weights.seek_relative(-1).unwrap();
    weights.write_all(&[byte[0] ^ 1]).unwrap();
    drop(weights);

    tokio::runtime::Runtime::new().unwrap().block_on(async {
        let engine = Engine::<Cpu>::new().await.unwrap();
        let piece = {
            let model = engine.load_language_model(&original).await.unwrap();
            let mut state = model.create_empty_state(Some(128), 1234).unwrap();
            advance(&model, &mut state, &[1, 2, 3]).await;
            state.capture().await.unwrap()
        };
        let header = StatePieceHeader::read_from(&piece.to_bytes().unwrap()[..140]).unwrap();
        {
            let model = engine.load_language_model(dir).await.unwrap();
            model.check_state_compatibility(&header).unwrap();
            let mut state = model.restore_state(&piece).await.unwrap();
            assert_eq!(digest(&state.capture().await.unwrap()), digest(&piece));
        }

        let attention =
            &mut config["decoder_config"]["transformer_config"]["layer_configs"][attention]["mixer"]["body_config"];
        let window = attention["sliding_window_size"].as_u64().unwrap_or(0);
        attention["sliding_window_size"] = serde_json::json!(if window == 8 {
            16
        } else {
            8
        });
        fs::write(dir.join("config.json"), serde_json::to_vec(&config).unwrap()).unwrap();
        let model = engine.load_language_model(dir).await.unwrap();
        assert!(matches!(model.check_state_compatibility(&header), Err(StateError::Incompatible)));
        assert!(matches!(model.restore_state(&piece).await, Err(StateError::Incompatible)));
    });
}
