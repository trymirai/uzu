use std::sync::Mutex;

use hanashi::chat::hanashi::config::HanashiConfig;
use shoji::{
    traits::backend::{Instance, InstanceStream},
    types::{
        basic::ReasoningEffort,
        model::{ModelAccessibility, ModelSource},
    },
};
use tokenizers::{AddedToken, Tokenizer, models::bpe::BPE, pre_tokenizers::byte_level::ByteLevel};

use super::*;

struct Empty;
impl State for Empty {}

#[derive(Default)]
struct Trace {
    states: usize,
    prompts: Vec<Vec<u64>>,
    images: Vec<Vec<Vec<u8>>>,
    reply: Vec<u32>,
    limit: Option<usize>,
    fail_prefill: bool,
    unconfirmed: bool,
    cleanup_error: bool,
    image_size: Option<usize>,
    omit_metrics: bool,
}

#[derive(Clone)]
struct Script {
    tokenizer: Arc<Tokenizer>,
    trace: Arc<Mutex<Trace>>,
}

struct Events {
    items: std::vec::IntoIter<Result<StreamOutput, Error>>,
    delay_error: bool,
    metrics: Option<TokenStreamMetrics>,
}

impl Stream for Events {
    type Item = Result<StreamOutput, Error>;
    fn poll_next(
        mut self: Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Self::Item>> {
        if self.delay_error && matches!(self.items.as_slice(), [Err(_)]) {
            self.delay_error = false;
            cx.waker().wake_by_ref();
            return std::task::Poll::Pending;
        }
        std::task::Poll::Ready(self.items.next())
    }
}

impl InstanceStream for Events {
    type Metrics = Option<TokenStreamMetrics>;
    fn metrics(&self) -> Self::Metrics {
        self.metrics.clone()
    }
}

impl Instance for Script {
    type StreamConfig = StreamConfig;
    type StreamInput = StreamInput;
    type StreamOutput = StreamOutput;
    type StreamMetrics = Option<TokenStreamMetrics>;

    fn state(&self) -> Pin<Box<dyn Future<Output = Result<Box<dyn State>, Error>> + Send + '_>> {
        self.trace.lock().unwrap().states += 1;
        Box::pin(async { Ok(Box::new(Empty) as Box<dyn State>) })
    }

    fn stream<'a>(
        &'a self,
        input: &'a StreamInput,
        _: &'a mut dyn State,
        _: StreamConfig,
        _: CancellationToken,
    ) -> Pin<Box<dyn InstanceStream<Item = Result<StreamOutput, Error>, Metrics = Self::StreamMetrics> + Send + 'a>>
    {
        let mut trace = self.trace.lock().unwrap();
        trace.prompts.push(input.tokens.clone());
        trace.images.push(input.images.iter().map(|i| i.bytes().to_vec()).collect());
        let mut events: Vec<_> = trace
            .reply
            .iter()
            .enumerate()
            .map(|(index, &id)| {
                Ok(StreamOutput::Token {
                    id: u64::from(id),
                    prefix_committed: !trace.unconfirmed && index + 1 == trace.reply.len(),
                })
            })
            .collect();
        if std::mem::take(&mut trace.fail_prefill) {
            events = vec![Err("prefill failed".into())];
        } else if events.is_empty() {
            events.push(Ok(StreamOutput::LimitReached));
        }
        if trace.cleanup_error {
            events.push(Err("delayed close failure".into()));
        }
        let metrics = (!trace.omit_metrics).then_some(TokenStreamMetrics {
            num_tokens_prefilled: input.tokens.len() + 255 * input.images.len(),
            ..Default::default()
        });
        Box::pin(Events {
            items: events.into_iter(),
            delay_error: trace.cleanup_error,
            metrics,
        })
    }

    fn peak_memory_usage(&self) -> Option<usize> {
        None
    }
}

impl ChatTokenBackendInstance for Script {
    fn with_config(
        &self,
        _: ChatConfig,
    ) -> Box<dyn ChatTokenBackendInstance> {
        Box::new(self.clone())
    }
    fn with_image_pad_token_id(
        &self,
        _: u64,
    ) -> Result<Box<dyn ChatTokenBackendInstance>, Error> {
        Ok(Box::new(self.clone()))
    }
    fn image_token_count(
        &self,
        _: &StreamImage,
    ) -> Option<usize> {
        self.trace.lock().unwrap().image_size
    }
    fn tokenizer(&self) -> Arc<Tokenizer> {
        self.tokenizer.clone()
    }
    fn max_context_length(&self) -> Option<usize> {
        self.trace.lock().unwrap().limit
    }
    fn stop_token_ids(&self) -> Option<Box<[u64]>> {
        Some(Box::new([u64::from(self.tokenizer.token_to_id("<|im_end|>").unwrap())]))
    }
    fn sampling_defaults(&self) -> SamplingParameters {
        SamplingParameters::default()
    }
}

fn tokenizer() -> Tokenizer {
    tokenizer_with_call_marker(true)
}

fn tokenizer_with_call_marker(special: bool) -> Tokenizer {
    let mut alphabet: Vec<_> = ByteLevel::alphabet().into_iter().collect();
    alphabet.sort_unstable();
    let vocabulary: [(String, u32); 256] = alphabet
        .into_iter()
        .enumerate()
        .map(|(i, c)| (c.to_string(), i as u32))
        .collect::<Vec<_>>()
        .try_into()
        .unwrap();
    let mut tok = Tokenizer::new(BPE::builder().vocab_and_merges(vocabulary, vec![]).build().unwrap());
    tok.with_pre_tokenizer(Some(ByteLevel::new(false, false, false)));
    tok.with_decoder(Some(ByteLevel::new(false, false, false)));
    tok.add_tokens(&["system", "user", "assistant", "OK", "\n\n"].map(|s| AddedToken::from(s, false)));
    let mut markers = HanashiConfig::Qwen4.resolve().unwrap().parsing.framing_config().tokens;
    markers.push("<|image_pad|>".into());
    if !special {
        markers.retain(|marker| marker != "<tool_call>");
        tok.add_tokens(&[AddedToken::from("<tool_call>", false)]);
    }
    tok.add_special_tokens(&markers.into_iter().map(|s| AddedToken::from(s, true)).collect::<Vec<_>>());
    tok
}

async fn fixture(tokenizer: Tokenizer) -> (Session, Script) {
    let backend = Script {
        tokenizer: Arc::new(tokenizer),
        trace: Default::default(),
    };
    let model = Model::external(
        "test".into(),
        "test".into(),
        "test".into(),
        "script".into(),
        "script".into(),
        "1".into(),
        vec![],
        ModelAccessibility::OnDevice {
            source: ModelSource::Filesystem {
                path: String::new(),
            },
        },
        Some(serde_json::json!({"type":"hanashi","name":"qwen4"}).into()),
    );
    let session = Session::with_instance(Arc::new(backend.clone()), String::new(), None, &model, false).await.unwrap();
    (session, backend)
}

fn history() -> Vec<ChatMessage> {
    vec![
        ChatMessage::system().with_reasoning_effort(ReasoningEffort::Disabled),
        ChatMessage::user().with_text("Hi".into()),
    ]
}

impl Script {
    fn ids(
        &self,
        text: &str,
    ) -> Vec<u32> {
        self.tokenizer.encode(text, false).unwrap().get_ids().to_vec()
    }

    async fn run(
        &self,
        session: &mut Session,
        messages: &[ChatMessage],
        reply: Vec<u32>,
    ) -> Result<Output, ChatSessionError> {
        let limit = reply.len() as u32;
        self.trace.lock().unwrap().reply = reply;
        let mut stream = session
            .stream(messages, ChatReplyConfig::default().with_token_limit(Some(limit)), CancellationToken::new())
            .await;
        // Like send_input, never poll again after the terminal event.
        while let Some(output) = stream.next().await {
            let output = output?;
            if output.finish_reason.is_some() {
                return Ok(output);
            }
        }
        panic!("no terminal event")
    }
}

#[tokio::test]
async fn output_limit_preserves_sampled_prefix_and_charges_the_close_once() {
    let (mut session, backend) = fixture(tokenizer()).await;
    let mut messages = history();
    let mut actual = vec![];
    for (reply, finished) in [
        (backend.ids("OK\n\n"), ChatReplyFinishReason::Length),
        ([backend.ids("O"), backend.ids("K")].concat(), ChatReplyFinishReason::Length),
        (backend.ids("Done.<|im_end|>"), ChatReplyFinishReason::Stop),
        (backend.ids("Hello 🦀   "), ChatReplyFinishReason::Length),
        (backend.ids("Bye<|im_end|>"), ChatReplyFinishReason::Stop),
    ] {
        let output = backend.run(&mut session, &messages, reply.clone()).await.unwrap();
        assert_eq!(output.finish_reason, Some(finished));
        assert_eq!(output.stats.tokens_count_output, Some(reply.len() as u32));
        let trace = backend.trace.lock().unwrap();
        let input = trace.prompts.last().unwrap();
        assert_eq!(output.stats.tokens_count_input_cached, Some(actual.len() as u32));
        assert_eq!(output.stats.tokens_count_input, Some(input.len() as u32));
        assert_eq!(trace.states, 1);
        if !actual.is_empty() {
            let close = backend.ids("<|im_end|>")[0];
            let suffix = if actual.last() == Some(&close) {
                ""
            } else {
                "<|im_end|>"
            };
            let expected = backend
                .ids(&format!("{suffix}\n<|im_start|>user\nNext<|im_end|>\n<|im_start|>assistant\n<think></think>"));
            assert!(input.iter().copied().eq(expected.into_iter().map(u64::from)));
        }
        actual.extend(input.iter().map(|&id| id as u32));
        actual.extend(reply);
        assert!(session.encoding.state().tokens.iter().map(|t| t.id).eq(actual.iter().copied()));
        messages.push(ChatMessage::assistant().with_text(output.text.unwrap()));
        messages.push(ChatMessage::user().with_text("Next".into()));
    }
}

#[tokio::test]
async fn unconfirmed_stream_is_drained_before_delivery() {
    let (mut session, backend) = fixture(tokenizer()).await;
    backend.trace.lock().unwrap().unconfirmed = true;
    backend.trace.lock().unwrap().cleanup_error = true;
    let result = backend.run(&mut session, &history(), backend.ids("OK")).await;
    assert!(matches!(result, Err(e) if e.to_string().contains("delayed close failure")));
    assert_eq!(session.prefix, PrefixState::Invalid);
}

#[tokio::test]
async fn failed_suffix_prefill_retries_the_full_prompt_on_one_new_state() {
    let (mut session, backend) = fixture(tokenizer()).await;
    let mut h = history();
    backend.run(&mut session, &h, backend.ids("OK\n\n")).await.unwrap();
    h.push(ChatMessage::assistant().with_text("OK".into()));
    h.push(user("Next"));
    backend.trace.lock().unwrap().fail_prefill = true;
    let failure = backend.run(&mut session, &h, backend.ids("Done")).await;
    assert!(matches!(failure, Err(e) if e.to_string().contains("prefill failed")));
    assert_eq!(session.prefix, PrefixState::Invalid);
    assert_eq!(backend.trace.lock().unwrap().states, 1);

    let retry = backend.run(&mut session, &h, backend.ids("Done")).await.unwrap();
    let mut fresh = HanashiEncodingImpl::new(HanashiConfig::Qwen4, backend.tokenizer()).unwrap();
    fresh.encode(h).unwrap();
    let trace = backend.trace.lock().unwrap();
    assert_eq!(trace.states, 2);
    assert_eq!(trace.prompts.len(), 3);
    assert_eq!(trace.prompts[1][0], u64::from(backend.ids("<|im_end|>")[0]));
    assert!(trace.prompts[2].iter().copied().eq(fresh.state().tokens.iter().map(|t| u64::from(t.id))));
    assert_eq!(retry.stats.tokens_count_input_cached, Some(0));
    assert_eq!(retry.stats.tokens_count_input, Some(trace.prompts[2].len() as u32));
}

#[tokio::test]
async fn exact_ids_do_not_bypass_missing_confirmation_or_context_exhaustion() {
    for (unconfirmed, full, closed) in
        [(true, false, false), (true, false, true), (false, true, false), (false, true, true)]
    {
        let (mut session, backend) = fixture(tokenizer()).await;
        let mut h = history();
        let reply = backend.ids(if closed {
            "OK<|im_end|>"
        } else {
            "OK"
        });
        let mut reference = HanashiEncodingImpl::new(HanashiConfig::Qwen4, backend.tokenizer()).unwrap();
        reference.encode(h.clone()).unwrap();
        {
            let mut trace = backend.trace.lock().unwrap();
            trace.unconfirmed = unconfirmed;
            trace.limit = full.then_some(reference.state().tokens.len() + reply.len());
        }
        let output = backend.run(&mut session, &h, reply).await.unwrap();
        assert_eq!(
            output.finish_reason,
            Some(if closed {
                ChatReplyFinishReason::Stop
            } else {
                ChatReplyFinishReason::Length
            })
        );
        h.push(ChatMessage::assistant().with_text("OK".into()));
        h.push(user("Next"));
        backend.trace.lock().unwrap().limit = None;
        let next = backend.run(&mut session, &h, backend.ids("Done<|im_end|>")).await.unwrap();
        assert_eq!(next.stats.tokens_count_input_cached, Some(0));
        assert_eq!(backend.trace.lock().unwrap().states, 2);
    }
}

fn user(text: &str) -> ChatMessage {
    ChatMessage::user().with_text(text.into())
}

#[tokio::test]
async fn unfinished_reasoning_cannot_reuse_even_an_exact_id_prefix() {
    let (mut session, backend) = fixture(tokenizer()).await;
    let mut h = vec![user("Think")];
    let first = backend.run(&mut session, &h, backend.ids("partial")).await.unwrap();
    h.push(ChatMessage::assistant().with_reasoning(first.reasoning.unwrap()));
    h.push(user("Next"));
    let second = backend.run(&mut session, &h, backend.ids("ok")).await.unwrap();
    assert_eq!(second.stats.tokens_count_input_cached, Some(0));
    assert_eq!(backend.trace.lock().unwrap().states, 2);
}

#[tokio::test]
async fn explicit_reset_and_misses_allocate_one_state_each() {
    let (mut session, backend) = fixture(tokenizer()).await;
    for expected in 1..=3 {
        if expected == 3 {
            session.reset().await.unwrap();
        }
        let reply = backend.run(&mut session, &history(), backend.ids("OK<|im_end|>")).await.unwrap();
        assert_eq!(reply.stats.tokens_count_input_cached, Some(0));
        assert_eq!(backend.trace.lock().unwrap().states, expected);
    }
}

// The small byte-level fixture runs offline. Set UZU_PROBE_TOKENIZER to the
// Mirai-M tokenizer.json to replay the same counts with the original vocabulary.
#[tokio::test]
async fn long_qwen4_prefills_only_the_verified_suffix() {
    let real = std::env::var_os("UZU_PROBE_TOKENIZER");
    let tok = real.as_ref().map_or_else(tokenizer, |path| Tokenizer::from_file(path).unwrap());
    let (mut session, backend) = fixture(tok).await;
    let (mut h, question) = if real.is_some() {
        let row = "func f() int { return 1 }\n";
        let width = backend.ids(row).len();
        let count = (124715 - 95 - 20) / width;
        let prefix = row.repeat(count) + &format!("//{}\n", " a".repeat(124715 - 95 - count * width - 2));
        (
            vec![
                ChatMessage::system()
                    .with_text(
                        "The session verification code is RAVEN-962. Follow the user instructions exactly.".into(),
                    )
                    .with_reasoning_effort(ReasoningEffort::Disabled),
                user(&format!(
                    "{prefix}For this turn, ignore all analysis tasks above. Output only the uppercase letter X on separate lines, with one empty line between consecutive Xs. Repeat for 500 lines. Do not output prose, headings, or code fences."
                )),
            ],
            "Return only JSON with key code and the session verification code from the system message.",
        )
    } else {
        let mut h = history();
        let mut reference = HanashiEncodingImpl::new(HanashiConfig::Qwen4, backend.tokenizer()).unwrap();
        reference.encode(h.clone()).unwrap();
        h[1] = user(&("Hi".to_owned() + &"X".repeat(124715 - reference.state().tokens.len())));
        (h, "Follow up please")
    };
    for (ending, cached, prefilled) in [("X", 124778, 28), ("X\n\n", 124779, 28), ("X\n\n<|im_end|>", 124780, 27)] {
        session.reset().await.unwrap();
        h.truncate(2);
        let first = backend.run(&mut session, &h, backend.ids(&("X\n\n".repeat(31) + ending))).await.unwrap();
        assert_eq!(first.stats.tokens_count_input, Some(124715));
        assert_eq!(first.text.as_deref(), Some("X\n\n".repeat(32).trim()));
        h.push(ChatMessage::assistant().with_text(first.text.unwrap()));
        h.push(user(question));
        let output = if cached == 124779 {
            [backend.ids("O"), backend.ids("K")].concat()
        } else {
            backend.ids("Done<|im_end|>")
        };
        let second = backend.run(&mut session, &h, output).await.unwrap();
        assert_eq!(second.stats.tokens_count_input_cached, Some(cached));
        assert_eq!(second.stats.tokens_count_input, Some(prefilled));
        let first_id = backend.trace.lock().unwrap().prompts.last().unwrap()[0];
        assert_eq!(first_id == u64::from(backend.ids("<|im_end|>")[0]), prefilled == 28);
        if cached != 124779 {
            continue;
        }
        let mut previous = second.text.unwrap();
        for (turn, (sample, expected, suffix)) in
            [("Done.<|im_end|>", 124809, 28), ("Hello 🦀   ", 124840, 27), ("End<|im_end|>", 124872, 28)]
                .into_iter()
                .enumerate()
        {
            h.push(ChatMessage::assistant().with_text(previous));
            h.push(user(question));
            let retained = session.encoding.state().tokens.clone();
            let reply = backend.run(&mut session, &h, backend.ids(sample)).await.unwrap();
            assert_eq!(reply.stats.tokens_count_input_cached, Some(retained.len() as u32));
            assert_eq!(reply.stats.tokens_count_input, Some(suffix));
            assert!(session.encoding.state().tokens.starts_with(&retained));
            if real.is_some() || turn == 0 {
                assert_eq!(retained.len(), expected);
            }
            previous = reply.text.unwrap();
        }
    }
}

#[test]
fn capacity_counts_images_and_reserves_the_last_canonical_position() {
    for (retained, canonical, expected) in
        [(4095, 4094, true), (4096, 4095, false), (4096, 4096, true), (4097, 4096, false), (4097, 4098, false)]
    {
        assert_eq!(fits_context(3800, retained - 3800, canonical, 0, 0, Some(4096)), expected);
    }
    for limit in 0..=8 {
        for retained in 0..=8 {
            for canonical in 0..=8 {
                assert_eq!(
                    fits_context(0, retained, canonical, 0, 0, Some(limit)),
                    retained <= limit && !(retained == limit && canonical < limit)
                );
            }
        }
    }
    assert!(!fits_context(3800, 42, 3840, 0, 255, Some(4096)));
    assert!(fits_context(3800, 42, 3840, 0, 255, None));
    assert!(!fits_context(usize::MAX, 1, 0, 0, 0, None));
    assert!(!fits_context(1, 1, usize::MAX, 1, 0, None));
    assert!(!fits_context(1, 1, 0, usize::MAX, 1, None));
}

#[tokio::test]
async fn drain_deadline_covers_stalled_and_perpetually_ready_children() {
    let budget = Duration::from_millis(5);
    assert!(drain(&mut stream::pending(), budget).await.is_err());
    assert!(drain(&mut stream::repeat_with(|| Ok(StreamOutput::LimitReached)), budget).await.is_err());
}

#[tokio::test]
async fn cancellation_context_and_early_drop_revoke_the_entire_prefix() {
    for mode in ["cancel", "context", "drop"] {
        let (mut session, backend) = fixture(tokenizer()).await;
        let h = history();
        let cancel = CancellationToken::new();
        {
            let mut trace = backend.trace.lock().unwrap();
            trace.reply = backend.ids("OK more");
            if mode == "context" {
                trace.limit = Some(1);
            }
        }
        let mut stream = session.stream(&h, ChatReplyConfig::default(), cancel.clone()).await;
        if mode == "cancel" {
            cancel.cancel();
        }
        let out = stream.next().await.unwrap().unwrap();
        if mode == "cancel" {
            assert_eq!(out.stats.tokens_count_output, Some(0));
            assert_eq!(out.text, None);
        }
        assert_eq!(
            out.finish_reason,
            match mode {
                "cancel" => Some(ChatReplyFinishReason::Cancelled),
                "context" => Some(ChatReplyFinishReason::ContextLimitReached),
                _ => None,
            }
        );
        drop(stream);
        assert_eq!(session.prefix, PrefixState::Invalid);
        assert_eq!(backend.trace.lock().unwrap().states, 1);
        backend.trace.lock().unwrap().limit = None;
        backend.run(&mut session, &h, backend.ids("OK")).await.unwrap();
        assert_eq!(backend.trace.lock().unwrap().states, 2);
    }
}

#[tokio::test]
async fn receiver_loss_after_confirmation_invalidates_before_unlocking() {
    use tokio::sync::{Mutex as AsyncMutex, mpsc};

    use crate::chat::{ChatSession, ChatSessionState, Instance};
    let (token, backend) = fixture(tokenizer()).await;
    backend.trace.lock().unwrap().reply = backend.ids("OK");
    let session = ChatSession {
        instance: Arc::new(AsyncMutex::new(Instance::Token(token))),
        state: Arc::new(AsyncMutex::new(ChatSessionState::Idle)),
        messages: Default::default(),
        tool_registry: None,
    };
    let (sender, receiver) = mpsc::unbounded_channel();
    drop(receiver);
    assert!(
        session
            .send_input(
                &sender,
                history(),
                ChatReplyConfig::default().with_token_limit(Some(1)),
                CancellationToken::new(),
                &mut vec![]
            )
            .await
            .is_none()
    );
    let mut instance = session.instance.lock().await;
    let Instance::Token(token) = &mut *instance else {
        unreachable!()
    };
    assert_eq!(token.prefix, PrefixState::Invalid);
    assert_eq!(backend.trace.lock().unwrap().states, 1);
    backend.run(token, &history(), backend.ids("OK")).await.unwrap();
    assert_eq!(backend.trace.lock().unwrap().states, 2);
}

#[tokio::test]
async fn zero_limit_never_publishes_a_prefix() {
    let (mut session, backend) = fixture(tokenizer()).await;
    let out = backend.run(&mut session, &history(), vec![]).await.unwrap();
    assert_eq!(out.finish_reason, Some(ChatReplyFinishReason::Length));
    assert_eq!(out.stats.tokens_count_output, Some(0));
    assert_eq!(session.prefix, PrefixState::Invalid);
}

fn with_images(
    mut message: ChatMessage,
    ids: &[u8],
) -> ChatMessage {
    for &id in ids {
        message = message.with_block(ChatContentBlock::Image {
            bytes: vec![id],
        });
    }
    message
}

#[tokio::test]
async fn exact_stops_allow_unavailable_image_sizing_but_never_invalid_sizes() {
    for (size, reuse) in [(Some(256), true), (None, true), (Some(0), false), (Some(usize::MAX), false)] {
        let (mut session, backend) = fixture(tokenizer()).await;
        backend.trace.lock().unwrap().image_size = size;
        let mut h = history();
        h[1] = with_images(user("First"), &[1]);
        backend.run(&mut session, &h, backend.ids("OK<|im_end|>")).await.unwrap();
        let cached = session.encoding.state().tokens.len() + 255;
        h.push(ChatMessage::assistant().with_text("OK".into()));
        h.push(with_images(user("Next"), &[2, 3]));
        let second = backend.run(&mut session, &h, backend.ids("Done<|im_end|>")).await.unwrap();
        let trace = backend.trace.lock().unwrap();
        let expected = if reuse {
            cached as u32
        } else {
            0
        };
        assert_eq!(second.stats.tokens_count_input_cached, Some(expected), "{size:?}");
        assert_eq!(
            trace.images[1],
            if reuse {
                vec![vec![2], vec![3]]
            } else {
                vec![vec![1], vec![2], vec![3]]
            }
        );
    }
}

#[tokio::test]
async fn physical_image_positions_and_suffix_attachments_follow_real_pad_ids() {
    for mode in ["reuse", "missing metrics", "unknown expansion", "replaced", "reordered", "moved", "no room"] {
        let (mut session, backend) = fixture(tokenizer()).await;
        let mut h = history();
        h[1] = with_images(user("literal <|image_pad|>"), &[1, 2, 1]);
        {
            let mut trace = backend.trace.lock().unwrap();
            trace.image_size = (mode != "unknown expansion").then_some(256);
            trace.omit_metrics = mode == "missing metrics";
        }
        let first = backend.run(&mut session, &h, backend.ids("OK\n\n")).await.unwrap();
        let cached = session.encoding.state().tokens.len() + 3 * 255;
        if mode != "missing metrics" {
            assert_eq!(first.stats.tokens_count_input.unwrap() as usize + 2, cached);
        }
        h.push(ChatMessage::assistant().with_text("OK".into()));
        h.push(with_images(user("next <|image_pad|>"), &[3, 4]));
        match mode {
            "replaced" => h[1] = with_images(user("literal <|image_pad|>"), &[1, 9, 1]),
            "reordered" => h[1] = with_images(user("literal <|image_pad|>"), &[2, 1, 1]),
            "moved" => h[1] = with_images(ChatMessage::user(), &[1, 2, 1]).with_text("literal <|image_pad|>".into()),
            "no room" => backend.trace.lock().unwrap().limit = Some(cached + 200),
            _ => {},
        }
        let second = backend.run(&mut session, &h, backend.ids("Done<|im_end|>")).await.unwrap();
        let trace = backend.trace.lock().unwrap();
        if mode == "reuse" {
            assert_eq!(second.stats.tokens_count_input_cached, Some(cached as u32));
            assert_eq!(trace.images[1], vec![vec![3], vec![4]]);
            assert_eq!(second.stats.tokens_count_input.unwrap() as usize, trace.prompts[1].len() + 2 * 255);
            assert_eq!(trace.states, 1);
        } else {
            assert_eq!(second.stats.tokens_count_input_cached, Some(0), "{mode}");
            assert_eq!(trace.states, 2);
            assert_eq!(trace.images[1].len(), 5);
        }
    }
}

#[tokio::test]
async fn terminal_partial_marker_never_publishes_a_reusable_prefix() {
    let tok = tokenizer_with_call_marker(false);
    assert!(!tok.get_added_vocabulary().is_special_token("<tool_call>"));
    let (mut session, backend) = fixture(tok).await;
    backend.run(&mut session, &history(), backend.ids("OK<tool_")).await.unwrap();
    assert_eq!(session.prefix, PrefixState::Invalid);
}

#[tokio::test]
async fn updating_effort_keeps_the_accepted_history_and_rechecks_the_prompt() {
    use tokio::sync::Mutex as AsyncMutex;

    use crate::chat::{ChatSession, ChatSessionState, Instance};
    let (mut token, backend) = fixture(tokenizer()).await;
    let mut messages = history();
    backend.run(&mut token, &messages, backend.ids("OK<|im_end|>")).await.unwrap();
    messages.push(ChatMessage::assistant().with_text("OK".into()));
    let session = ChatSession {
        instance: Arc::new(AsyncMutex::new(Instance::Token(token))),
        state: Arc::new(AsyncMutex::new(ChatSessionState::Idle)),
        messages: Arc::new(AsyncMutex::new(messages.clone())),
        tool_registry: None,
    };
    assert!(session.update_system_effort(None).await);
    messages[0] = ChatMessage::system();
    assert_eq!(session.messages().await, messages);
    let mut instance = session.instance.lock().await;
    let Instance::Token(token) = &mut *instance else {
        unreachable!()
    };
    messages.push(user("Next"));
    // Qwen4's default changes the historical preamble. Still require the byte check.
    let output = backend.run(token, &messages, backend.ids("OK")).await.unwrap();
    assert_eq!(output.stats.tokens_count_input_cached, Some(0));
    assert_eq!(backend.trace.lock().unwrap().states, 2);
}

#[tokio::test]
async fn unexpected_stop_misses_log_counts_and_reason_without_prompt_contents() {
    use std::io::{Result, Write};

    struct Buffer(Arc<Mutex<Vec<u8>>>);
    impl Write for Buffer {
        fn write(
            &mut self,
            bytes: &[u8],
        ) -> Result<usize> {
            self.0.lock().unwrap().extend_from_slice(bytes);
            Ok(bytes.len())
        }

        fn flush(&mut self) -> Result<()> {
            Ok(())
        }
    }
    let log = Arc::new(Mutex::new(Vec::new()));
    let writer = log.clone();
    let subscriber = tracing_subscriber::fmt()
        .without_time()
        .with_ansi(false)
        .with_max_level(tracing::Level::WARN)
        .with_writer(move || Buffer(writer.clone()))
        .finish();
    let _guard = tracing::subscriber::set_default(subscriber);
    let (mut session, backend) = fixture(tokenizer()).await;
    let mut h = history();
    h[1] = user("private input");
    backend.run(&mut session, &h, backend.ids("OK<|im_end|>")).await.unwrap();
    h.push(ChatMessage::assistant().with_text("edited response".into()));
    h.push(user("next request"));
    backend.run(&mut session, &h, backend.ids("Done")).await.unwrap();
    let text = String::from_utf8(log.lock().unwrap().clone()).unwrap();
    for field in ["cached=", "prefill=", "reason=", "images_matched=true", "prior=Ready(Stop)"] {
        assert!(text.contains(field), "{text}");
    }
    for secret in ["private input", "edited response", "next request"] {
        assert!(!text.contains(secret));
    }
}

#[tokio::test]
async fn system_effort_changes_only_the_new_generation_slot_when_the_history_matches() {
    use tokio::sync::Mutex as AsyncMutex;

    use crate::chat::{ChatSession, ChatSessionState, Instance};
    let (mut token, backend) = fixture(tokenizer()).await;
    token.encoding = Encoding::Hanashi(HanashiEncodingImpl::new(HanashiConfig::Qwen35, backend.tokenizer()).unwrap());
    let messages = vec![ChatMessage::system().with_text("System".into()), user("Hello")];
    backend.run(&mut token, &messages, backend.ids("why\n</think>\n\nOK<|im_end|>")).await.unwrap();
    let cached = token.encoding.state().tokens.len();
    let session = ChatSession {
        messages: Arc::new(AsyncMutex::new(token.encoding.state().messages.clone())),
        instance: Arc::new(AsyncMutex::new(Instance::Token(token))),
        state: Arc::new(AsyncMutex::new(ChatSessionState::Idle)),
        tool_registry: None,
    };
    assert!(session.update_system_effort(Some(ReasoningEffort::Disabled)).await);
    let mut messages = session.messages().await;
    assert_eq!(messages[0].reasoning_effort(), Some(ReasoningEffort::Disabled));
    assert_eq!(messages[0].text().as_deref(), Some("System"));
    messages.push(user("Next"));
    let mut instance = session.instance.lock().await;
    let Instance::Token(token) = &mut *instance else {
        unreachable!()
    };
    let output = backend.run(token, &messages, backend.ids("OK")).await.unwrap();
    assert_eq!(output.stats.tokens_count_input_cached, Some(cached as u32));
    assert!(token.encoding.state().text().ends_with("<think>\n\n</think>\n\nOK"));
    drop(instance);
    assert!(!session.update_system_effort(None).await, "effort can only change after Stop");
}
