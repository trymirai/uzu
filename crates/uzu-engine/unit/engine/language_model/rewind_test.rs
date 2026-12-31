use futures::executor::block_on;
use uzu_engine_macros::uzu_test;

use crate::{
    backends::common::Backend,
    engine::{
        Engine,
        language_model::{
            LanguageModel,
            state::LanguageModelState,
            stream::{LanguageModelInput, SamplingMethod},
        },
    },
    tests::{helpers::for_each_non_cpu_backend, path::get_test_model_path},
};

fn reply<B: Backend>(
    model: &LanguageModel<B>,
    state: &mut LanguageModelState<B>,
    input: &[LanguageModelInput],
) -> Vec<u64> {
    let mut options = model.default_stream_options();
    options.sampling_method = SamplingMethod::Greedy;
    let mut stream = model.stream(input, state, options).unwrap_or_else(|error| panic!("{error}"));
    let tokens = (0..32).map_while(|_| block_on(stream.generate()).unwrap_or_else(|error| panic!("{error}"))).collect();
    block_on(stream.close()).unwrap_or_else(|error| panic!("{error}"));
    tokens
}

/// `TEST_MODEL` is a registry id or a model directory. Its attention layers must not have a sliding window.
#[uzu_test]
#[ignore]
fn reply_after_rewind_matches_fresh_prefill() {
    use LanguageModelInput::{Snapshot, Tokens};

    let model_path = get_test_model_path();
    for_each_non_cpu_backend!(|B| {
        let engine = block_on(Engine::<B>::new()).unwrap();
        let model = tokio::runtime::Runtime::new().unwrap().block_on(engine.load_language_model(&model_path)).unwrap();
        let tokenize = |text: &str| -> Vec<u64> {
            model.tokenizer().encode(text, false).unwrap().get_ids().iter().map(|&id| u64::from(id)).collect()
        };
        let prompt = tokenize(&"The quick brown fox jumps over the lazy dog. ".repeat(150));
        let other = tokenize(" Now write a haiku about it.");
        let empty_state = || model.create_empty_state(Some(4096), 0).unwrap();

        for position in [0, 1, 700, prompt.len() - 5] {
            let (before, after) = prompt.split_at(position);
            // Same batches as before and after the rewind.
            let expected = reply(&model, &mut empty_state(), &[Tokens(before), Snapshot, Tokens(&other)]);

            let mut state = empty_state();
            reply(&model, &mut state, &[Tokens(before), Snapshot, Tokens(after)]);
            for _ in 0..2 {
                assert_eq!(block_on(model.rewind(&mut state, &[before, &other].concat())).unwrap(), Some(position));
                assert_eq!(state.tokens(), before);
                assert_eq!(reply(&model, &mut state, &[Tokens(&other)]), expected, "snapshot at {position}");
            }
        }

        let mut state = empty_state();
        assert_eq!(block_on(model.rewind(&mut state, &prompt)).unwrap(), None, "no snapshot");
        reply(&model, &mut state, &[Tokens(&prompt), Snapshot, Tokens(&other)]);
        assert_eq!(block_on(model.rewind(&mut state, &[&other[..], &prompt].concat())).unwrap(), None, "other prefix");
    });
}

/// `TEST_MODEL` is a model directory with a speculator.
#[uzu_test]
#[ignore]
fn drafts_keep_the_reply() {
    use LanguageModelInput::Tokens;

    let model_path = get_test_model_path();
    for_each_non_cpu_backend!(|B| {
        let engine = block_on(Engine::<B>::new()).unwrap();
        let mut model =
            tokio::runtime::Runtime::new().unwrap().block_on(engine.load_language_model(&model_path)).unwrap();
        let text = "The quick brown fox jumps over the lazy dog. ".repeat(20);
        let prompt: Vec<u64> =
            model.tokenizer().encode(text, false).unwrap().get_ids().iter().map(|&id| u64::from(id)).collect();

        let drafted = reply(&model, &mut model.create_empty_state(Some(4096), 0).unwrap(), &[Tokens(&prompt)]);
        assert!(model.speculator.take().is_some(), "no speculator");
        let plain = reply(&model, &mut model.create_empty_state(Some(4096), 0).unwrap(), &[Tokens(&prompt)]);
        assert_eq!(drafted, plain);
    });
}
