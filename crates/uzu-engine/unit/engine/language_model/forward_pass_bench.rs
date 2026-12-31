use std::{cell::OnceCell, fs, ops::Range, sync::Arc, time::Duration};

use criterion::{BenchmarkId, Criterion, Throughput};
use futures::executor::block_on;
use tokenizers::Tokenizer;
use uzu_engine_macros::uzu_bench;

use crate::{
    backends::common::{
        Backend, CommandBufferCompleted, CommandBufferEncoding, CommandBufferExecutable, CommandBufferPending, Context,
        capture_matcher::CAPTURE_MATCHER,
    },
    encodable_block::{batch_topology::BatchTopology, decoder::Decoder, transformer::TransformerState},
    engine::{Engine, language_model::LanguageModel},
    tests::{helpers::for_each_non_cpu_backend, path::get_test_model_path},
};

const PROMPT: &str = "Tell me about London. Include its history, landmarks, culture, geography, and modern economy.";
const DECODE_BATCHES: &[u32] = &[1, 4, 8];
const PREFILL_BATCHES: &[u32] = &[128, 512, 2048];

struct ForwardPassFixture<B: Backend> {
    _runtime: tokio::runtime::Runtime,
    engine: Arc<Engine<B>>,
    model: LanguageModel<B>,
    allocation_pool: Arc<B::AllocationPool>,
    prompt_tokens: Vec<u32>,
    state_capacity: u32,
}

impl<B: Backend> ForwardPassFixture<B> {
    fn load() -> Self {
        let model_path = get_test_model_path();
        let tokenizer = Tokenizer::from_bytes(fs::read(model_path.join("tokenizer.json")).unwrap()).unwrap();
        let prompt_tokens = tokenizer.encode(PROMPT, true).unwrap().get_ids().to_vec();
        assert!(!prompt_tokens.is_empty());

        let runtime = tokio::runtime::Runtime::new().expect("failed to create tokio runtime");
        let engine = runtime.block_on(Engine::<B>::new()).unwrap_or_else(|e| panic!("failed to create engine: {e}"));
        let model = runtime
            .block_on(engine.load_language_model(&model_path))
            .unwrap_or_else(|e| panic!("failed to load model: {e}"));
        let allocation_pool = engine.context.create_allocation_pool();

        let max_prefill = *PREFILL_BATCHES.last().unwrap();
        let desired_capacity = prompt_tokens.len() as u32 + max_prefill + 32;
        let state_capacity = model.recommended_context_length().map_or(desired_capacity, |c| desired_capacity.min(c));

        Self {
            _runtime: runtime,
            engine,
            model,
            allocation_pool,
            prompt_tokens,
            state_capacity,
        }
    }

    fn create_state(&self) -> TransformerState<B> {
        self.model
            .decoder
            .create_empty_state(Some(self.state_capacity), &self.engine.context)
            .unwrap_or_else(|e| panic!("create_empty_state: {e}"))
    }
}

fn run_single_pass<B: Backend>(
    decoder: &Decoder<B>,
    state: &mut TransformerState<B>,
    context: &B::Context,
    allocation_pool: &Arc<B::AllocationPool>,
    label: &str,
    prefix_len: u32,
    tokens: &[u32],
    output_range: Range<u32>,
) -> Duration {
    let rows = tokens.len() as u32;
    let topology = BatchTopology::flat(rows);
    let accept_all: Box<[u32]> = (0..rows).collect();

    state.prepare(prefix_len, rows).expect("state.prepare");
    let _capture = CAPTURE_MATCHER.capture::<B>(context, label).unwrap();
    let mut cb = context.create_command_buffer(Some(label), Some(allocation_pool.clone())).unwrap();
    let token_ids = cb.allocate_constant_from_slice(tokens).unwrap();
    let ngram_read = decoder.has_ngram_embeddings().then(|| decoder.start_ngram_read(state, tokens, None, None));
    let pass = decoder
        .begin(&token_ids, &topology, Some(output_range.into()), &mut cb)
        .unwrap_or_else(|e| panic!("decoder.begin: {e}"));
    let output = decoder.finish(pass, &topology, state, &mut cb).unwrap_or_else(|e| panic!("decoder.finish: {e}"));
    if let Some(rows) = output.input_rows {
        decoder.embedding().read_input_rows(rows, tokens).unwrap();
    }
    if let Some(read) = ngram_read {
        decoder.finish_ngram_read(state, read).unwrap();
    }
    drop(token_ids);
    let completed = block_on(cb.end_encoding().submit().wait_until_completed()).unwrap();
    let gpu_time = completed.gpu_execution_time().unwrap();

    // Clear unaccepted DeltaNet/NGram suffix outside the timed command buffer.
    let mut reset_cb = context.create_command_buffer(None, Some(allocation_pool.clone())).unwrap();
    state.encode_accept(&topology, &accept_all, &mut reset_cb).unwrap();
    block_on(reset_cb.end_encoding().submit().wait_until_completed()).unwrap();
    gpu_time
}

fn run_forward_pass_bench<B: Backend>(c: &mut Criterion) {
    let backend_name = std::any::type_name::<B>().rsplit("::").next().unwrap();
    let group_name = format!("{backend_name}/ForwardPass");
    let mut group = c.benchmark_group(&group_name);
    group.sample_size(10);
    group.warm_up_time(Duration::from_millis(500));
    group.measurement_time(Duration::from_secs(1));

    // Lazily load TEST_MODEL only if a ForwardPass benchmark is actually selected by Criterion's filter.
    let fixture = OnceCell::<ForwardPassFixture<B>>::new();

    for &rows in PREFILL_BATCHES {
        let bench_name = format!("{group_name}/prefill/{rows}");
        group.throughput(Throughput::Elements(u64::from(rows)));
        group.bench_function(BenchmarkId::new("prefill", rows), |b| {
            let f = fixture.get_or_init(ForwardPassFixture::<B>::load);
            assert!(rows <= f.state_capacity, "prefill rows ({rows}) exceeds state capacity ({})", f.state_capacity);
            let mut state = f.create_state();
            let tokens: Vec<u32> = f.prompt_tokens.iter().copied().cycle().take(rows as usize).collect();
            b.iter_custom(|iters| {
                (0..iters)
                    .map(|_| {
                        run_single_pass(
                            &f.model.decoder,
                            &mut state,
                            &f.engine.context,
                            &f.allocation_pool,
                            &bench_name,
                            0,
                            &tokens,
                            (rows - 1)..rows,
                        )
                    })
                    .sum()
            });
        });
    }

    for &rows in DECODE_BATCHES {
        let bench_name = format!("{group_name}/decode/{rows}");
        group.throughput(Throughput::Elements(u64::from(rows)));
        group.bench_function(BenchmarkId::new("decode", rows), |b| {
            let f = fixture.get_or_init(ForwardPassFixture::<B>::load);
            let mut state = f.create_state();
            let prefix_len = f.prompt_tokens.len() as u32;
            run_single_pass(
                &f.model.decoder,
                &mut state,
                &f.engine.context,
                &f.allocation_pool,
                "prefill prompt",
                0,
                &f.prompt_tokens,
                (prefix_len - 1)..prefix_len,
            );
            let tokens: Vec<u32> = f.prompt_tokens.iter().copied().cycle().take(rows as usize).collect();
            b.iter_custom(|iters| {
                (0..iters)
                    .map(|_| {
                        run_single_pass(
                            &f.model.decoder,
                            &mut state,
                            &f.engine.context,
                            &f.allocation_pool,
                            &bench_name,
                            prefix_len,
                            &tokens,
                            0..rows,
                        )
                    })
                    .sum()
            });
        });
    }

    group.finish();
}

#[uzu_bench]
fn bench_forward_pass(mut c: Criterion) {
    for_each_non_cpu_backend!(|B| {
        run_forward_pass_bench::<B>(&mut c);
    });
}
