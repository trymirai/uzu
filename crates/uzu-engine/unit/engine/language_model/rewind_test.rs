use futures::executor::block_on;
use shoji::types::session::vision::{VisionImage, VisionPixelLayout};
use uzu_engine_macros::uzu_test;

use crate::{
    backends::common::Backend,
    engine::{
        Engine,
        language_model::{
            LanguageModel, Vision,
            state::LanguageModelState,
            stream::{LanguageModelInput, SamplingMethod},
            tests::{PROMPT, logits},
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
    // Batches of several tokens round differently: without drafts they pick words up to 0.5 below the top one.
    const GAP_LIMIT: f32 = 0.5;

    let model_path = get_test_model_path();
    for_each_non_cpu_backend!(|B| {
        let engine = block_on(Engine::<B>::new()).unwrap();
        let model = tokio::runtime::Runtime::new().unwrap().block_on(engine.load_language_model(&model_path)).unwrap();
        assert!(model.speculator.is_some(), "no speculator");
        let mut tokens = model.tokenizer().encode(PROMPT, true).unwrap().get_ids().to_vec();
        let prompt: Vec<u64> = tokens.iter().map(|&id| u64::from(id)).collect();
        let mut state = model.create_empty_state(Some(4096), 0).unwrap();
        let drafted = reply(&model, &mut state, &[LanguageModelInput::Tokens(&prompt)]);

        tokens.extend(drafted.iter().map(|&id| id as u32));
        let (logits, _) = logits(&engine, &model_path, &tokens, drafted.len()).unwrap();
        for (index, (&token, logits)) in
            drafted.iter().zip(logits.chunks_exact(model.vocab_size).skip(prompt.len() - 1)).enumerate()
        {
            let gap = logits.iter().max_by(|a, b| a.total_cmp(b)).unwrap().to_f32() - logits[token as usize].to_f32();
            assert!(gap <= GAP_LIMIT, "token {index} ({token}) is {gap} below the top one");
        }
    });
}

/// `TEST_MODEL` is a model directory with a vision encoder.
#[uzu_test]
#[ignore]
fn images_read_from_disk_keep_the_reply() {
    use LanguageModelInput::{Image, Snapshot, Tokens};

    let image = |width: u32, height: u32| VisionImage {
        pixels: (0..width * height * 3).map(|index| (index % 251) as u8).collect(),
        layout: VisionPixelLayout::RGB,
        width,
        height,
    };
    let [first, second, third] = [image(320, 256), image(500, 300), image(2000, 1500)];

    let model_path = get_test_model_path();
    for_each_non_cpu_backend!(|B| {
        let engine = block_on(Engine::<B>::new()).unwrap();
        let mut model =
            tokio::runtime::Runtime::new().unwrap().block_on(engine.load_language_model(&model_path)).unwrap();
        let tokens: Vec<u64> =
            model.tokenizer().encode(PROMPT, true).unwrap().get_ids().iter().map(|&id| u64::from(id)).collect();
        let tokens = Tokens(&tokens);
        let [first, second, third] = [&first, &second, &third].map(|image| Image {
            image,
            pad_token_id: 0,
        });

        let chat = |model: &LanguageModel<B>| {
            let mut state = model.create_empty_state(Some(8192), 0).unwrap();
            let two_images = reply(model, &mut state, &[tokens, first, second, tokens]);
            let next_turn = reply(model, &mut state, &[tokens, Snapshot, third, tokens]);
            let history = state.tokens().to_vec();
            assert!(block_on(model.rewind(&mut state, &history)).unwrap().is_some());
            assert_eq!(reply(model, &mut state, &[third, tokens]), next_turn, "after a rewind");
            [two_images, next_turn]
        };
        let expected = chat(&model);
        model.vision = Some(Vision::OnDisk {
            config: model.vision_config().unwrap().clone(),
            model_path: model_path.clone(),
        });
        assert_eq!(chat(&model), expected);
    });
}
