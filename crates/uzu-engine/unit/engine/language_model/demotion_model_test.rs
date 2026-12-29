use std::{fs, range::Range, sync::Arc, time::Duration};

use futures::executor::block_on;
use half::bf16;
use serde_json::json;
use uzu_engine_macros::uzu_test;

use crate::{
    backends::common::{
        Backend, BufferRef, CommandBufferCompleted, CommandBufferEncoding, CommandBufferExecutable,
        CommandBufferPending, Context,
    },
    data_type::DataType,
    encodable_block::{batch_topology::BatchTopology, transformer::TransformerState},
    engine::{Engine, language_model::LanguageModel},
    tests::{helpers::for_each_non_cpu_backend, path::get_test_model_path},
    utils::{ranges, size_for_shape::size_for_shape},
};

const EVAL_ROWS: u32 = 256;
const PREFILL_CHUNK: usize = 2048;
/// Rows of a pass and how often to time it.
const TIMED_PASSES: [(usize, usize); 3] = [(1, 41), (8, 41), (512, 5)];
/// Far above what INT4 rows cost. This catches broken attention, not a small loss of quality. The mean is no use here,
/// because single rows where the model is torn between two continuations dominate it.
const MEDIAN_KL_LIMIT: f64 = 1e-2;

struct Fixture<B: Backend> {
    engine: Arc<Engine<B>>,
    model: LanguageModel<B>,
    pool: Arc<B::AllocationPool>,
}

impl<B: Backend> Fixture<B> {
    fn load() -> Self {
        let runtime = tokio::runtime::Runtime::new().unwrap();
        let engine = runtime.block_on(Engine::<B>::new()).unwrap();
        let model = runtime
            .block_on(engine.load_language_model(&get_test_model_path()))
            .unwrap_or_else(|error| panic!("failed to load model: {error}"));
        let pool = engine.context.create_allocation_pool();
        Self {
            engine,
            model,
            pool,
        }
    }

    /// Runs `tokens` behind the cache and returns the GPU time, with the logits of every row if asked.
    fn pass(
        &self,
        state: &mut TransformerState<B>,
        tokens: &[u32],
        wants_logits: bool,
    ) -> (Duration, Vec<bf16>) {
        let context = &self.engine.context;
        let rows = tokens.len() as u32;
        let topology = BatchTopology::flat(rows);
        let first_output = if wants_logits {
            0
        } else {
            rows - 1
        };
        state.prepare(state.context_length(), rows).unwrap();
        let mut command_buffer = context.create_command_buffer(None, Some(self.pool.clone())).unwrap();
        let token_ids = command_buffer.allocate_constant_from_slice(tokens).unwrap();
        let decoder = &self.model.decoder;
        let pass = decoder
            .begin(&token_ids, &topology, Some((first_output..rows).into()), &mut command_buffer)
            .unwrap_or_else(|error| panic!("decoder.begin: {error}"));
        let ngram_read = decoder.has_ngram_embeddings().then(|| decoder.start_ngram_read(state, tokens, None, None));
        let output = decoder
            .finish(pass, &topology, state, &mut command_buffer)
            .unwrap_or_else(|error| panic!("decoder.finish: {error}"));
        if let Some(read) = ngram_read {
            decoder.finish_ngram_read(state, read).unwrap();
        }
        drop(token_ids);
        let readback = wants_logits.then(|| {
            let size = size_for_shape(&[rows, self.model.vocab_size as u32], DataType::BF16);
            let logits = output.logits.expect("an output range was requested");
            let mut readback = context.create_buffer_gpu(size).unwrap();
            command_buffer.encode_copy((&logits).subrange(..size), &mut readback);
            readback
        });
        state.encode_accept(&topology, &(0..rows).collect::<Box<[_]>>(), &mut command_buffer).unwrap();
        let completed = block_on(command_buffer.end_encoding().submit().wait_until_completed()).unwrap();
        let logits = readback.map_or(Vec::new(), |readback| block_on(context.copyout::<bf16>(&readback)).unwrap());
        (completed.gpu_execution_time().unwrap_or_default(), logits)
    }

    fn prefilled(
        &self,
        tokens: &[u32],
        chunk: usize,
    ) -> TransformerState<B> {
        let mut state =
            self.model.decoder.create_empty_state(Some(tokens.len() as u32 + 12288), &self.engine.context).unwrap();
        for chunk in tokens.chunks(chunk) {
            self.pass(&mut state, chunk, false);
        }
        state
    }
}

fn log_probabilities(logits: &[bf16]) -> Vec<f64> {
    let max = logits.iter().map(|logit| logit.to_f64()).fold(f64::NEG_INFINITY, f64::max);
    let log_sum = logits.iter().map(|logit| (logit.to_f64() - max).exp()).sum::<f64>().ln() + max;
    logits.iter().map(|logit| logit.to_f64() - log_sum).collect()
}

struct Comparison {
    mean_kl: f64,
    max_kl: f64,
    median_kl: f64,
    /// The rows with the largest KL.
    worst: Vec<(usize, f64)>,
    top1_agreement: f64,
    /// Mean negative log-likelihood of the text, INT8 and mixed.
    nll: [f64; 2],
}

/// Rows predict the token after them, so the last one has no target.
fn compare(
    tokens: &[u32],
    int8: &[bf16],
    mixed: &[bf16],
) -> Comparison {
    let vocab_size = int8.len() / tokens.len();
    let mut kls = Vec::new();
    let mut agreed = 0;
    let mut nll = [0.0; 2];
    for (row, (int8, mixed)) in int8.chunks_exact(vocab_size).zip(mixed.chunks_exact(vocab_size)).enumerate() {
        let (int8, mixed) = (log_probabilities(int8), log_probabilities(mixed));
        kls.push(int8.iter().zip(&mixed).map(|(p, q)| p.exp() * (p - q)).sum::<f64>());
        let top = |row: &[f64]| row.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
        agreed += usize::from(top(&int8) == top(&mixed));
        if let Some(&target) = tokens.get(row + 1) {
            nll[0] -= int8[target as usize] / (tokens.len() - 1) as f64;
            nll[1] -= mixed[target as usize] / (tokens.len() - 1) as f64;
        }
    }
    let mut worst: Vec<_> = kls.iter().copied().enumerate().collect();
    worst.sort_by(|a, b| b.1.total_cmp(&a.1));
    Comparison {
        median_kl: worst[worst.len() / 2].1,
        worst: worst[..4].to_vec(),
        mean_kl: kls.iter().sum::<f64>() / kls.len() as f64,
        max_kl: kls.iter().copied().fold(0.0, f64::max),
        top1_agreement: f64::from(agreed as u32) / kls.len() as f64,
        nll,
    }
}

fn median(mut times: Vec<Duration>) -> f64 {
    times.sort();
    times[times.len() / 2].as_secs_f64() * 1e3
}

/// Compares a cache with demoted rows with an INT8 one on a model: next-token distributions, GPU time and memory.
/// `TEST_TEXT` is a long text file; `TEST_PREFIX` is the cached length in tokens.
#[uzu_test]
#[ignore]
fn demoted_cache_matches_int8_on_a_model() {
    let prefix: usize = std::env::var("TEST_PREFIX").map_or(4096, |prefix| prefix.parse().unwrap());
    let text = fs::read_to_string(std::env::var("TEST_TEXT").expect("TEST_TEXT is not set")).unwrap();

    for_each_non_cpu_backend!(|B| {
        let fixture = Fixture::<B>::load();
        let tokens = fixture.model.tokenizer.encode(text.as_str(), false).unwrap().get_ids().to_vec();
        let eval_rows = EVAL_ROWS as usize;
        let cached = &tokens[..prefix];
        // Both caches read on through the text in step.
        let mut position = prefix;
        let mut read = |rows: usize| {
            position += rows;
            assert!(position <= tokens.len(), "the text is only {} tokens", tokens.len());
            &tokens[position - rows..position]
        };
        // Text from the demoted part, which the model can only predict by reading it back.
        let copied = &tokens[prefix * 3 / 10..prefix * 3 / 10 + eval_rows];

        let mut int8 = fixture.prefilled(cached, PREFILL_CHUNK);
        let Some(unit) = int8.demotion_unit_tiles() else {
            println!("no demotion on this device, timing INT8 only");
            for (rows, repeats) in TIMED_PASSES {
                let times = (0..repeats).map(|_| fixture.pass(&mut int8, read(rows), false).0).collect();
                let result = json!({"kind": "pass", "prefix": prefix, "case": "int8 only", "rows": rows, "int8_ms": median(times)});
                println!("RESULT {result}");
            }
            return;
        };
        // With `TEST_CONTROL` nothing is demoted and the caches differ in rounding only, which shows how far the model
        // itself amplifies tiny differences.
        let is_control = std::env::var_os("TEST_CONTROL").is_some();
        let chunk = if is_control {
            PREFILL_CHUNK / 2 - 24
        } else {
            PREFILL_CHUNK
        };
        let mut mixed = fixture.prefilled(cached, chunk);
        let tile_keys = mixed.demotion_tile_keys().unwrap();
        assert_eq!(int8.kv_mapped_bytes(), mixed.kv_mapped_bytes());
        println!(
            "prefix {prefix}, unit {} tokens, INT8 KV {:.1} MiB",
            unit * tile_keys,
            int8.kv_mapped_bytes() as f64 / 1048576.0
        );

        let units = prefix as u32 / (unit * tile_keys) * 4 / 5;
        let alternating: Vec<Range<u32>> =
            (0..units).step_by(2).map(|index| (index * unit..(index + 1) * unit).into()).collect();
        let contiguous: Vec<Range<u32>> = vec![(0..units * unit).into()];
        for (name, tiles) in [("none", Vec::new()), ("alternating", alternating), ("contiguous", contiguous)] {
            let tiles = if is_control {
                Vec::new()
            } else {
                tiles
            };
            let before = mixed.kv_mapped_bytes();
            let start = std::time::Instant::now();
            mixed.demote(&tiles, &fixture.engine.context).unwrap();
            let elapsed = start.elapsed();
            let demoted_tiles = ranges::count(&mixed.demoted_tiles());
            let int4_share = f64::from(demoted_tiles * tile_keys) / prefix as f64;
            assert_eq!(demoted_tiles, ranges::count(&tiles));
            assert_eq!(
                int8.kv_mapped_bytes() - mixed.kv_mapped_bytes(),
                demoted_tiles as usize * mixed.demotion_tile_saving(),
                "whole pages must be released"
            );
            println!(
                "{name}: {:.0}% INT4, KV {:.1} MiB ({:+.1}%), converted {:.1} MiB in {elapsed:.1?}",
                int4_share * 100.0,
                mixed.kv_mapped_bytes() as f64 / 1048576.0,
                (mixed.kv_mapped_bytes() as f64 / int8.kv_mapped_bytes() as f64 - 1.0) * 100.0,
                (before - mixed.kv_mapped_bytes()) as f64 / 1048576.0,
            );
            let result = json!({
                "kind": "conversion", "prefix": prefix, "case": name, "control": is_control, "int4_share": int4_share,
                "int8_bytes": int8.kv_mapped_bytes(), "mixed_bytes": mixed.kv_mapped_bytes(),
                "seconds": elapsed.as_secs_f64(),
            });
            println!("RESULT {result}");

            let next = read(eval_rows);
            for (label, tokens) in [("next", next), ("copy", copied)] {
                let [int8, mixed] = [&mut int8, &mut mixed].map(|state| fixture.pass(state, tokens, true).1);
                let result = compare(tokens, &int8, &mixed);
                println!(
                    "  {label}: KL mean {:.2e} max {:.2e}, top-1 agreement {:.1}%, NLL {:.4} -> {:.4}",
                    result.mean_kl,
                    result.max_kl,
                    result.top1_agreement * 100.0,
                    result.nll[0],
                    result.nll[1],
                );
                println!("    median KL {:.1e}, worst rows {:.2?}", result.median_kl, result.worst);
                let summary = json!({
                    "kind": "kl", "prefix": prefix, "case": name, "text": label, "control": is_control,
                    "int4_share": int4_share, "median_kl": result.median_kl, "mean_kl": result.mean_kl,
                    "max_kl": result.max_kl, "top1": result.top1_agreement, "nll_int8": result.nll[0],
                    "nll_int4": result.nll[1],
                });
                println!("RESULT {summary}");
                assert!(result.median_kl < MEDIAN_KL_LIMIT, "{name} {label}: median KL {}", result.median_kl);
            }

            // Interleaved, so that both caches see the same clocks and temperature.
            for (rows, repeats) in TIMED_PASSES {
                let mut times = [Vec::new(), Vec::new()];
                for _ in 0..repeats {
                    let tokens = read(rows);
                    times[0].push(fixture.pass(&mut int8, tokens, false).0);
                    times[1].push(fixture.pass(&mut mixed, tokens, false).0);
                }
                let [int8, mixed] = times.map(median);
                println!("  {rows} rows: {int8:.2} ms -> {mixed:.2} ms ({:+.1}%)", (mixed / int8 - 1.0) * 100.0);
                let result = json!({
                    "kind": "pass", "prefix": prefix, "case": name, "rows": rows, "int8_ms": int8, "int4_ms": mixed,
                    "int4_share": int4_share,
                });
                println!("RESULT {result}");
            }
        }
    });
}

/// What the device really holds after demotion and after the cache grows on, next to the bytes the cache maps. Heaps
/// go back to the system only as a whole.
#[cfg(target_os = "macos")]
#[uzu_test]
#[ignore]
fn demotion_shrinks_device_memory() {
    use metal::MTLDevice;

    use crate::backends::metal::Metal;

    const GROWTH: usize = 8192;

    let prefix: usize = std::env::var("TEST_PREFIX").map_or(4096, |prefix| prefix.parse().unwrap());
    let text = fs::read_to_string(std::env::var("TEST_TEXT").expect("TEST_TEXT is not set")).unwrap();
    let fixture = Fixture::<Metal>::load();
    let tokens = fixture.model.tokenizer.encode(text.as_str(), false).unwrap().get_ids().to_vec();
    let mib = |bytes: usize| bytes as f64 / 1048576.0;
    // Pages come back on a notification from the sparse queue, so wait until nothing changes any more.
    let settled = || {
        let mut size = fixture.engine.context.device.current_allocated_size();
        let mut unchanged = 0;
        while unchanged < 5 {
            std::thread::sleep(Duration::from_millis(100));
            let current = fixture.engine.context.device.current_allocated_size();
            unchanged = if current == size {
                unchanged + 1
            } else {
                0
            };
            size = current;
        }
        mib(size)
    };
    // The first passes also allocate scratch buffers, which the context keeps for the later ones.
    drop(fixture.prefilled(&tokens[..prefix], PREFILL_CHUNK));
    let before = settled();
    for demotes in [false, true] {
        let held = || settled() - before;
        let mut state = fixture.prefilled(&tokens[..prefix], PREFILL_CHUNK);
        let Some(unit) = state.demotion_unit_tiles() else {
            return;
        };
        let report = |step: &str, state: &TransformerState<Metal>| {
            let (mapped, held) = (mib(state.kv_mapped_bytes()), held());
            println!("demotes {demotes}, {step}: mapped {mapped:.0} MiB, device {held:+.0} MiB");
            let result = json!({
                "kind": "memory", "prefix": prefix, "demotes": demotes, "step": step, "mapped_mib": mapped,
                "device_mib": held,
            });
            println!("RESULT {result}");
        };
        report("prefilled", &state);
        if demotes {
            let units = prefix as u32 / (unit * state.demotion_tile_keys().unwrap()) * 4 / 5;
            state.demote(&[(0..units * unit).into()], &fixture.engine.context).unwrap();
            report("80% demoted", &state);
        }
        for chunk in tokens[prefix..prefix + GROWTH].chunks(PREFILL_CHUNK) {
            fixture.pass(&mut state, chunk, false);
        }
        report("grown", &state);
    }
}
