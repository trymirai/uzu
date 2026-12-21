use std::{
    any::Any,
    path::PathBuf,
    pin::Pin,
    sync::Arc,
    task::{Context, Poll},
};

use futures::{Stream, stream};
use shoji::{
    traits::{
        State,
        backend::{
            Error as ShojiBackendError, Instance as BackendInstance, InstanceStream, NoMetricsStream,
            chat_token::{
                Instance as ChatTokenBackendInstance, StreamConfig as ChatTokenStreamConfig,
                StreamInput as ChatTokenStreamInput, StreamMetrics as ChatTokenStreamMetrics,
                StreamOutput as ChatTokenStreamOutput, TokenStreamMetrics, TokenStreamOutput,
            },
        },
    },
    types::{
        basic::{BackendError, SamplingParameters, SamplingSeed},
        session::chat::ChatConfig,
    },
};
use tokenizers::Tokenizer;
use tokio_util::sync::CancellationToken;
use uzu_engine::{
    backends::Backend,
    engine::{
        Engine,
        language_model::{LanguageModel, stream::LanguageModelInput},
    },
};

use crate::engine::bridge::{
    chat_token_state::UzuChatTokenBackendInstanceState,
    helpers::{
        decode_images, error_to_stream_output, get_grammar, get_max_context_length, get_sampling_method,
        grammar_trigger_token_sequence, grammar_trigger_token_sequence_for_prompt, stream_error_to_backend_error,
    },
};

#[derive(Clone)]
pub struct UzuChatTokenBackendInstance<B: Backend> {
    engine: Arc<Engine<B>>,
    model: Arc<LanguageModel<B>>,
    config: ChatConfig,
    stop_token_ids: Vec<i32>,
    image_pad_token_id: Option<u64>,
    max_context_length: Option<u32>,
    sampling_defaults: SamplingParameters,
}

impl<B: Backend> UzuChatTokenBackendInstance<B> {
    pub async fn new(
        model_path: String,
        config: ChatConfig,
    ) -> Result<Self, ShojiBackendError> {
        let engine = Engine::<B>::new().await.map_err(|err| err.to_string())?;
        let model_path = PathBuf::from(model_path);
        let model = engine.load_language_model(&model_path).await.map_err(|err| err.to_string())?;

        let generation_config = model.generation_config();
        let stop_token_ids = generation_config.stop_token_ids.iter().map(|id| *id as i32).collect();
        let sampling_defaults = SamplingParameters {
            temperature: generation_config.temperature.map(|value| value as f64),
            top_k: generation_config.top_k.map(|value| value as i64),
            top_p: generation_config.top_p.map(|value| value as f64),
            min_p: generation_config.min_p.map(|value| value as f64),
            repetition_penalty: generation_config.repetition_penalty.map(|value| value as f64),
            suffix_repetition_length: generation_config.suffix_repetition_length.map(|value| value as i64),
        };
        let max_context_length = get_max_context_length(&model, config.context_length.clone());

        Ok(Self {
            engine,
            model: Arc::new(model),
            config,
            stop_token_ids,
            image_pad_token_id: None,
            max_context_length,
            sampling_defaults,
        })
    }
}

impl<B: Backend> BackendInstance for UzuChatTokenBackendInstance<B> {
    type StreamConfig = ChatTokenStreamConfig;
    type StreamInput = ChatTokenStreamInput;
    type StreamOutput = ChatTokenStreamOutput;
    type StreamMetrics = ChatTokenStreamMetrics;

    fn state(&self) -> Pin<Box<dyn Future<Output = Result<Box<dyn State>, ShojiBackendError>> + Send + '_>> {
        Box::pin(async move {
            let sampling_seed = match &self.config.sampling_seed {
                SamplingSeed::Default {} => rand::random(),
                SamplingSeed::Custom {
                    seed,
                } => *seed as u64,
            };
            self.model
                .create_empty_state(self.max_context_length, sampling_seed)
                .map_err(|err| ShojiBackendError::from(err.to_string()))
                .map(|state| Box::new(UzuChatTokenBackendInstanceState::new(state, sampling_seed)) as Box<dyn State>)
        })
    }

    fn stream<'a>(
        &'a self,
        input: &'a Self::StreamInput,
        state: &'a mut dyn State,
        config: Self::StreamConfig,
        cancel_token: CancellationToken,
    ) -> Pin<
        Box<
            dyn InstanceStream<Item = Result<Self::StreamOutput, ShojiBackendError>, Metrics = Self::StreamMetrics>
                + Send
                + 'a,
        >,
    > {
        let state = (state as &mut dyn Any).downcast_mut::<UzuChatTokenBackendInstanceState<B>>().unwrap();

        let ChatTokenStreamConfig {
            reply: config,
            grammar_trigger,
        } = config;
        let token_limit = config.token_limit.map(|count| count as usize);

        let grammar = if let Some(grammar_config) = config.grammar {
            let trigger_token_sequence =
                grammar_trigger_token_sequence(grammar_trigger.as_deref(), self.model.tokenizer());
            let trigger_token_sequence = grammar_trigger_token_sequence_for_prompt(
                trigger_token_sequence.as_deref(),
                &input.tokens,
                self.model.tokenizer(),
            );
            match get_grammar(grammar_config, self.model.tokenizer(), &self.stop_token_ids, trigger_token_sequence) {
                Ok(grammar) => Some(grammar),
                Err(err) => {
                    return Box::pin(NoMetricsStream::new(error_to_stream_output(BackendError::Grammar {
                        message: err.to_string(),
                    })));
                },
            }
        } else {
            None
        };

        let model_state = state.value.get_mut();
        model_state.set_sampling_seed(match config.sampling_seed {
            SamplingSeed::Default {} => state.sampling_seed,
            SamplingSeed::Custom {
                seed,
            } => seed as u64,
        });

        let sampling_method = match get_sampling_method::<B>(&self.model, &config.sampling_policy) {
            Ok(sampling_method) => sampling_method,
            Err(err) => {
                return Box::pin(NoMetricsStream::new(error_to_stream_output(BackendError::other(err))));
            },
        };

        let mut options = self.model.default_stream_options();
        options.sampling_method = sampling_method;
        options.grammar = grammar;

        let mut model_input = Vec::<LanguageModelInput>::new();
        let images = match decode_images(&self.model, &input.images) {
            Ok(images) => images,
            Err(err) => return Box::pin(NoMetricsStream::new(error_to_stream_output(err))),
        };
        if images.is_empty() {
            model_input.push(LanguageModelInput::Tokens(&input.tokens));
        } else {
            let Some(pad_token_id) = self.image_pad_token_id else {
                return Box::pin(NoMetricsStream::new(error_to_stream_output(BackendError::other(
                    "input has images but the chat config has no image pad token",
                ))));
            };
            let mut chunks = input.tokens.split(|&token| token == pad_token_id);
            for image in &images {
                if let Some(tokens) = chunks.next().filter(|tokens| !tokens.is_empty()) {
                    model_input.push(LanguageModelInput::Tokens(tokens));
                }
                model_input.push(LanguageModelInput::Image {
                    image,
                    pad_token_id,
                });
            }
            if let Some(tokens) = chunks.next().filter(|tokens| !tokens.is_empty()) {
                model_input.push(LanguageModelInput::Tokens(tokens));
            }
        }

        let stream = match self.model.stream(&model_input, model_state, options) {
            Ok(stream) => stream,
            Err(err) => {
                return Box::pin(NoMetricsStream::new(error_to_stream_output(stream_error_to_backend_error(err))));
            },
        };

        let metrics = stream.metrics().clone();
        let inner = stream::unfold(
            (Some(stream), 0, cancel_token.child_token()),
            move |(stream, mut tokens_generated, cancel_token)| async move {
                let mut stream = stream?;
                let sample = if cancel_token.is_cancelled() || token_limit == Some(0) {
                    Ok(None)
                } else {
                    stream
                        .generate()
                        .await
                        .map_err(|error| ShojiBackendError::from(stream_error_to_backend_error(error)))
                };
                if matches!(sample, Ok(Some(_))) {
                    tokens_generated += 1;
                }
                let output = finish_step(sample, tokens_generated, token_limit, &self.stop_token_ids, async {
                    cancel_token.cancel();
                    stream.close().await.map_err(|err| stream_error_to_backend_error(err).into())
                })
                .await;
                let finished = !matches!(
                    output,
                    Some(Ok(TokenStreamOutput::Token {
                        prefix_committed: false,
                        ..
                    }))
                );
                let metrics = stream.metrics().clone();
                output
                    .map(|output| ((output, metrics), ((!finished).then_some(stream), tokens_generated, cancel_token)))
            },
        );

        Box::pin(UzuChatTokenStream {
            inner: Box::pin(inner),
            metrics,
        })
    }

    fn peak_memory_usage(&self) -> Option<usize> {
        self.engine.peak_memory_usage()
    }
}

impl<B: Backend> ChatTokenBackendInstance for UzuChatTokenBackendInstance<B> {
    fn with_config(
        &self,
        config: ChatConfig,
    ) -> Box<dyn ChatTokenBackendInstance> {
        Box::new(Self {
            max_context_length: get_max_context_length(&self.model, config.context_length.clone()),
            config,
            ..self.clone()
        })
    }

    fn with_image_pad_token_id(
        &self,
        image_pad_token_id: u64,
    ) -> Result<Box<dyn ChatTokenBackendInstance>, ShojiBackendError> {
        Ok(Box::new(Self {
            image_pad_token_id: Some(image_pad_token_id),
            ..self.clone()
        }))
    }

    fn image_token_count(
        &self,
        image: &shoji::traits::backend::chat_token::StreamImage,
    ) -> Option<usize> {
        let decoded = crate::vision::decode_image(&image.bytes).ok()?;
        self.model.image_token_count(&decoded)
    }

    fn tokenizer(&self) -> Arc<Tokenizer> {
        self.model.tokenizer().clone()
    }

    fn max_context_length(&self) -> Option<usize> {
        self.max_context_length.map(|max_context_length| max_context_length as usize)
    }

    fn stop_token_ids(&self) -> Option<Box<[u64]>> {
        Some(self.stop_token_ids.iter().map(|id| *id as u64).collect())
    }

    fn sampling_defaults(&self) -> SamplingParameters {
        self.sampling_defaults
    }
}

// The receiver can drop the stream as soon as it sees the Nth token.
// Accept that token (and discard unreturned proposals) before exposing it.
async fn finish_step(
    sample: Result<Option<u64>, ShojiBackendError>,
    generated: usize,
    limit: Option<usize>,
    stops: &[i32],
    close: impl Future<Output = Result<(), ShojiBackendError>>,
) -> Option<Result<TokenStreamOutput, ShojiBackendError>> {
    let output = match sample {
        Ok(Some(id)) => {
            let prefix_committed = limit == Some(generated) || stops.contains(&(id as i32));
            let event = TokenStreamOutput::Token {
                id,
                prefix_committed,
            };
            if !prefix_committed {
                return Some(Ok(event));
            }
            Some(Ok(event))
        },
        Ok(None) => (limit == Some(0)).then_some(Ok(TokenStreamOutput::LimitReached)),
        Err(error) => Some(Err(error)),
    };
    if let Err(error) = close.await
        && !matches!(output, Some(Err(_)))
    {
        return Some(Err(error));
    }
    output
}

struct UzuChatTokenStream<S> {
    inner: Pin<Box<S>>,
    metrics: TokenStreamMetrics,
}

impl<S> Stream for UzuChatTokenStream<S>
where
    S: Stream<Item = (Result<TokenStreamOutput, ShojiBackendError>, TokenStreamMetrics)>,
{
    type Item = Result<TokenStreamOutput, ShojiBackendError>;

    fn poll_next(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<TokenStreamOutput, ShojiBackendError>>> {
        let self_mut = self.get_mut();
        self_mut.inner.as_mut().poll_next(cx).map(|item| {
            item.map(|(output, metrics)| {
                self_mut.metrics = metrics;
                output
            })
        })
    }
}

impl<S> InstanceStream for UzuChatTokenStream<S>
where
    S: Stream<Item = (Result<TokenStreamOutput, ShojiBackendError>, TokenStreamMetrics)>,
{
    type Metrics = ChatTokenStreamMetrics;

    fn metrics(&self) -> Self::Metrics {
        Some(self.metrics.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn only_publish_a_terminal_token_after_closing_the_emitted_part_of_a_batch() {
        for (limit, stops) in [(Some(2), vec![]), (None, vec![12]), (Some(2), vec![12])] {
            let mut accepted = Vec::new();
            let batch = [11, 12, 13, 14];
            for (index, &id) in batch.iter().take(2).enumerate() {
                let event = finish_step(Ok(Some(id)), index + 1, limit, &stops, async {
                    tokio::task::yield_now().await;
                    accepted.extend_from_slice(&batch[..=index]);
                    Ok(())
                })
                .await
                .unwrap()
                .unwrap();
                let TokenStreamOutput::Token {
                    id: emitted,
                    prefix_committed,
                } = event
                else {
                    panic!()
                };
                assert_eq!(emitted, id);
                assert_eq!(prefix_committed, index == 1);
                assert_eq!(accepted.is_empty(), index == 0);
            }
            assert_eq!(accepted, [11, 12]);
        }
    }

    #[tokio::test]
    async fn close_errors_replace_success_and_preserve_generation_errors() {
        for sample in [Ok(Some(7)), Ok(None)] {
            let event = finish_step(sample, 1, Some(1), &[], async { Err("close failed".into()) }).await;
            assert!(matches!(event,Some(Err(e)) if e.to_string()=="close failed"));
        }
        let event = finish_step(Err("generation".into()), 0, None, &[], async { Err("cleanup".into()) }).await;
        assert!(matches!(event,Some(Err(e)) if e.to_string()=="generation"));
        let zero = finish_step(Ok(None), 0, Some(0), &[], async { Ok(()) }).await;
        assert!(matches!(zero, Some(Ok(TokenStreamOutput::LimitReached))));
    }
}
