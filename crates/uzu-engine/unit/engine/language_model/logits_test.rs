use std::{
    error::Error,
    fs,
    path::{Path, PathBuf},
    sync::Arc,
    time::Duration,
};

use derive_more::Debug;
use futures::executor::block_on;
use half::bf16;
use thiserror::Error;
use tokenizers::Tokenizer;
use uzu_engine_macros::uzu_test;

use crate::{
    backends::{
        common::{
            Backend, BufferRef, CommandBufferCompleted, CommandBufferEncoding, CommandBufferExecutable,
            CommandBufferPending, Context,
        },
        cpu::Cpu,
    },
    data_type::DataType,
    encodable_block::{batch_topology::BatchTopology, decoder::DecoderError},
    engine::{Engine, language_model::EngineLoadLanguageModelError},
    tests::{helpers::for_each_non_cpu_backend, path::get_test_model_path},
    utils::size_for_shape::size_for_shape,
};

pub(super) const PROMPT: &str = "The quick brown fox jumps over the lazy dog. In 1969 Apollo 11 landed on the Moon, \
                                 and Neil Armstrong took the first steps on its surface. Write a short Python function \
                                 that returns the sum of two integers:";
const DECODE_STEPS: usize = 8;
const MEAN_KL_LIMIT: f64 = 5e-3;
const MAX_KL_LIMIT: f64 = 2.5e-2;

#[derive(Debug, Error)]
pub(super) enum LogitsError<B: Backend> {
    #[error("Load error: {0}")]
    Load(#[from] EngineLoadLanguageModelError<B>),
    #[error("Decoder error: {0}")]
    Decoder(#[from] DecoderError<B>),
    #[error("Backend error: {0}")]
    Backend(#[source] B::Error),
}

/// Logits of every position of `tokens` (a prefill, then `decode_steps` single-token steps), and the longest GPU
/// time of one command buffer.
pub(super) fn logits<B: Backend>(
    engine: &Arc<Engine<B>>,
    model_path: &Path,
    tokens: &[u32],
    decode_steps: usize,
) -> Result<(Vec<bf16>, Option<Duration>), LogitsError<B>> {
    // Loading blocks on GPU work itself (Metal prepares weight layouts), which a `futures` executor cannot nest.
    let runtime = tokio::runtime::Runtime::new().expect("failed to create tokio runtime");
    let model = runtime.block_on(engine.load_language_model(model_path))?;
    let context = &engine.context;
    let mut state =
        model.decoder.create_empty_state(model.recommended_context_length(), context).map_err(LogitsError::Backend)?;
    let allocation_pool = context.create_allocation_pool();

    let (prefill, decode) = tokens.split_at(tokens.len() - decode_steps);
    let mut logits = Vec::new();
    let mut longest = None;
    for chunk in std::iter::once(prefill).chain(decode.chunks(1)) {
        let rows = chunk.len() as u32;
        state.prepare(state.context_length(), rows).map_err(LogitsError::Backend)?;
        let mut command_buffer =
            context.create_command_buffer(None, Some(allocation_pool.clone())).map_err(LogitsError::Backend)?;
        let token_ids = command_buffer.allocate_constant_from_slice(chunk).map_err(LogitsError::Backend)?;
        let topology = BatchTopology::flat(rows);

        let pass = model.decoder.begin(&token_ids, &topology, Some((0..rows).into()), &mut command_buffer)?;
        let output = model.decoder.finish(pass, &topology, &mut state, &mut command_buffer)?;
        if let Some(rows) = output.input_rows {
            model.decoder.embedding().read_input_rows(rows, chunk).unwrap();
        }

        state
            .encode_accept(&topology, &(0..rows).collect::<Box<[u32]>>(), &mut command_buffer)
            .map_err(LogitsError::Backend)?;

        // A backend may round a scratch buffer up, so the copy names the logits' own size.
        let size = size_for_shape(&[rows, model.vocab_size as u32], DataType::BF16);
        let chunk_logits = output.logits.expect("an output range was requested");
        let mut readback = context.create_buffer_gpu(size).map_err(LogitsError::Backend)?;
        command_buffer.encode_copy((&chunk_logits).subrange(..size), &mut readback);
        drop(token_ids);

        let completed =
            block_on(command_buffer.end_encoding().submit().wait_until_completed()).map_err(LogitsError::Backend)?;
        longest = longest.max(completed.gpu_execution_time());
        logits.extend(block_on(context.copyout::<bf16>(&readback)).map_err(LogitsError::Backend)?);
    }
    Ok((logits, longest))
}

#[cfg(backend = "vulkan")]
fn does_not_fit(error: &(dyn Error + 'static)) -> bool {
    use crate::backends::vulkan::{Error as VkError, VkBufferError};

    std::iter::successors(Some(error), |error| (*error).source())
        .any(|error| matches!(error.downcast_ref(), Some(VkError::Buffer(VkBufferError::DoesNotFit { .. }))))
}
// Constants can't outlive the command buffer they were allocated from, so the rest of the pass gets
// its own copy of the ids.

#[cfg(not(backend = "vulkan"))]
fn does_not_fit(_error: &(dyn Error + 'static)) -> bool {
    false
}

fn log_probabilities(logits: &[bf16]) -> Vec<f64> {
    let max = logits.iter().map(|logit| logit.to_f64()).fold(f64::NEG_INFINITY, f64::max);
    let log_sum = logits.iter().map(|logit| (logit.to_f64() - max).exp()).sum::<f64>().ln() + max;
    logits.iter().map(|logit| logit.to_f64() - log_sum).collect()
}

/// KL(golden || logits) of one position, in nats.
fn kl_divergence(
    golden: &[bf16],
    logits: &[bf16],
) -> f64 {
    let (golden, logits) = (log_probabilities(golden), log_probabilities(logits));
    golden.iter().zip(&logits).map(|(golden, logits)| golden.exp() * (golden - logits)).sum()
}

/// Compares every GPU backend with the CPU's next-token distributions. `TEST_MODEL` is a registry id or a model
/// directory; `TEST_GOLDEN` is the CPU logits file, written by the CPU when missing.
#[uzu_test]
#[ignore]
fn next_token_distributions_match_cpu_golden() {
    let model_path = get_test_model_path();
    let model_name = model_path.file_name().expect("the model path has no directory name").to_string_lossy();
    let golden_path = PathBuf::from(std::env::var("TEST_GOLDEN").expect("TEST_GOLDEN is not set"));

    let tokenizer = Tokenizer::from_bytes(fs::read(model_path.join("tokenizer.json")).unwrap()).unwrap();
    let tokens = tokenizer.encode(PROMPT, true).unwrap().get_ids().to_vec();
    assert!(tokens.len() > DECODE_STEPS, "the prompt is {} tokens", tokens.len());

    let golden: Vec<bf16> = if golden_path.exists() {
        let bytes = fs::read(&golden_path).unwrap();
        bytes.as_chunks::<2>().0.iter().map(|bytes| bf16::from_bits(u16::from_le_bytes(*bytes))).collect()
    } else {
        println!("{model_name}: computing golden logits on the CPU into {}", golden_path.display());
        let engine = block_on(Engine::<Cpu>::new()).unwrap();
        let (golden, _) = logits(&engine, &model_path, &tokens, DECODE_STEPS).unwrap();
        let bytes = golden.iter().flat_map(|logit| logit.to_bits().to_le_bytes()).collect::<Vec<u8>>();
        fs::write(&golden_path, bytes).unwrap();
        println!("{model_name}: wrote {}", golden_path.display());
        golden
    };
    assert!(
        !golden.is_empty() && golden.len().is_multiple_of(tokens.len()),
        "{} holds {} logits, not a multiple of {} tokens",
        golden_path.display(),
        golden.len(),
        tokens.len()
    );
    let vocab_size = golden.len() / tokens.len();

    for_each_non_cpu_backend!(|B| {
        let engine = block_on(Engine::<B>::new()).unwrap();
        let device = engine.context.device_name().unwrap_or(<B as Backend>::NAME).to_owned();
        match logits(&engine, &model_path, &tokens, DECODE_STEPS) {
            Ok((logits, longest)) => {
                assert_eq!(logits.len(), golden.len(), "{model_name} on {device}: logits size");
                let divergences = golden
                    .chunks_exact(vocab_size)
                    .zip(logits.chunks_exact(vocab_size))
                    .map(|(golden, logits)| kl_divergence(golden, logits))
                    .collect::<Vec<f64>>();
                let mean = divergences.iter().sum::<f64>() / divergences.len() as f64;
                let max = divergences.iter().copied().fold(0.0, f64::max);
                println!(
                    "{model_name} on {device} against {}: {} tokens, KL mean {mean:.3e}, max {max:.3e} nats, longest \
                     command buffer {longest:?}",
                    golden_path.display(),
                    tokens.len()
                );
                assert!(
                    mean.is_finite() && mean < MEAN_KL_LIMIT && max < MAX_KL_LIMIT,
                    "{model_name} on {device}: KL mean {mean:.3e} (limit {MEAN_KL_LIMIT:e}), max {max:.3e} (limit \
                     {MAX_KL_LIMIT:e})"
                );
            },
            Err(error) if does_not_fit(&error) => println!("{model_name} on {device}: does not fit ({error})"),
            Err(error) => panic!("{model_name} on {device}: {error}"),
        }
    });
}
