use std::{pin::Pin, sync::Arc, time::Duration};

use futures::{Stream, StreamExt, stream};
use hanashi::{
    Encoding as EncodingTrait,
    chat::{Completion, Encoding, EncodingConfig, hanashi::HanashiEncodingImpl},
};
use kiban::time::Instant;
use shoji::{
    traits::{
        State,
        backend::{
            Error,
            chat_message::{Output, ToolCallState},
            chat_token::{
                Backend, Instance as ChatTokenBackendInstance, StreamConfig, StreamImage, StreamInput, StreamOutput,
                TokenStreamMetrics,
            },
        },
    },
    types::{
        basic::{SamplingParameters, Token, TokenId},
        model::{Checkpoint, Model},
        session::chat::{
            ChatConfig, ChatContentBlock, ChatMessage, ChatReplyConfig, ChatReplyFinishReason,
            ChatReplySpeculatorStats, ChatReplyStats, ReplyEnergy,
        },
    },
};
use tokio_util::sync::CancellationToken;

#[cfg(any(target_os = "macos", target_os = "ios"))]
use crate::util::power::{EnergyMeasurement, EnergyRecorder};
use crate::{
    chat::{
        ChatSessionError,
        image::{ImageHash, get_image_hashes, get_msg_images},
    },
    util::helpers::error_stream,
};

const CLEANUP_TIMEOUT: Duration = Duration::from_secs(5);

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum PrefixState {
    Empty,
    Invalid,
    Ready(Completion),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PrefillReason {
    HistoryOrBoundary,
    ImagesChanged,
    ImagePlaceholders,
    ImageSize,
    ContextCapacity,
}

pub struct Session {
    instance: Arc<dyn ChatTokenBackendInstance>,
    state: Box<dyn State>,
    encoding: Encoding,
    input: StreamInput,
    stop_token_ids: Box<[u64]>,
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    energy_recorder: EnergyRecorder,
    prefix: PrefixState,
    cached_image_ids: Vec<ImageHash>,
    image_extra_tokens: Option<usize>,
    // Declared last: the model files stay in place until everything reading them is gone.
    _checkpoint: Option<Checkpoint>,
}

impl Session {
    pub async fn create_instance(
        backend: &dyn Backend,
        config: ChatConfig,
        reference: String,
    ) -> Result<Arc<dyn ChatTokenBackendInstance>, ChatSessionError> {
        let instance = backend.instance(reference, config).await.map_err(ChatSessionError::from)?;
        Ok(Arc::from(instance))
    }

    pub async fn with_instance(
        instance: Arc<dyn ChatTokenBackendInstance>,
        _reference: String,
        checkpoint: Option<Checkpoint>,
        model: &Model,
        _measure_energy: bool,
    ) -> Result<Self, ChatSessionError> {
        let encoding_config: Option<EncodingConfig> = model
            .encoding
            .as_ref()
            .map(|value| serde_json::from_str::<EncodingConfig>(value.json.as_str()))
            .transpose()
            .map_err(|error| ChatSessionError::Loading {
                message: format!("Failed to parse encoding config: {error}"),
            })?;

        #[cfg(not(target_family = "wasm"))]
        let tokenizer_location = hanashi::chat::TokenizerLocation::Directory {
            path: _reference,
            name: None,
        };

        let encoding = match encoding_config {
            Some(EncodingConfig::Hanashi {
                config,
            }) => HanashiEncodingImpl::new(config, instance.tokenizer()).map(Encoding::Hanashi).map_err(|err| {
                ChatSessionError::Loading {
                    message: format!("can not create harmony encoding: {err}"),
                }
            }),
            #[cfg(not(target_family = "wasm"))]
            Some(EncodingConfig::Harmony {
                config,
            }) => hanashi::chat::harmony::HarmonyEncodingImpl::new(config, tokenizer_location)
                .map(Encoding::Harmony)
                .map_err(|err| ChatSessionError::Loading {
                    message: format!("can not create harmony encoding: {err}"),
                }),
            None => Err(ChatSessionError::Loading {
                message: "can not get encoding config".to_string(),
            }),
        }?;
        let instance = match encoding.image_pad_token_id() {
            Some(id) => Arc::from(instance.with_image_pad_token_id(u64::from(id)).map_err(ChatSessionError::from)?),
            None => instance,
        };
        let state = instance.state().await.map_err(ChatSessionError::from)?;
        let stop_token_ids = instance.stop_token_ids().ok_or_else(|| ChatSessionError::Loading {
            message: "stop_token_ids is None".to_string(),
        })?;

        Ok(Self {
            instance,
            state,
            encoding,
            input: StreamInput::default(),
            stop_token_ids,
            #[cfg(any(target_os = "macos", target_os = "ios"))]
            energy_recorder: EnergyRecorder::new(_measure_energy),
            prefix: PrefixState::Empty,
            cached_image_ids: Vec::new(),
            image_extra_tokens: Some(0),
            _checkpoint: checkpoint,
        })
    }

    pub async fn reset(&mut self) -> Result<(), ChatSessionError> {
        self.invalidate_prefix();
        self.encoding.reset().map_err(ChatSessionError::backend)?;
        self.state_reset().await?;
        self.cached_image_ids.clear();
        self.prefix = PrefixState::Empty;
        Ok(())
    }

    pub(super) fn completed_turn(&self) -> bool {
        self.prefix == PrefixState::Ready(Completion::Stop)
    }

    pub(super) fn invalidate_prefix(&mut self) {
        self.prefix = PrefixState::Invalid;
    }

    pub async fn stream<'a>(
        &'a mut self,
        input: &'a [ChatMessage],
        config: ChatReplyConfig,
        cancel_token: CancellationToken,
    ) -> Pin<Box<dyn Stream<Item = Result<Output, ChatSessionError>> + Send + 'a>> {
        let time_start = Instant::now();

        if self.prefix == PrefixState::Invalid
            && let Err(error) = self.reset().await
        {
            return error_stream(error);
        }

        // Consume readiness before doing anything fallible. Dropping an unfinished
        // stream never publishes a prefix, even if some tokens were decoded.
        let prior = std::mem::replace(&mut self.prefix, PrefixState::Invalid);
        let cached_tokens_input = match self.prepare_input(input, prior).await {
            Ok(cached_tokens) => cached_tokens,
            Err(error) => return error_stream(error),
        };

        let instance = self.instance.as_ref();
        #[cfg(any(target_os = "macos", target_os = "ios"))]
        let energy_measurement = match self.energy_recorder.begin() {
            Ok(measurement) => measurement,
            Err(error) => return error_stream(error.into()),
        };
        let time_prefill_start = Instant::now();
        let cancel_token = cancel_token.child_token();
        let stream_config = StreamConfig {
            reply: config.clone(),
            grammar_trigger: self.encoding.grammar_trigger().map(str::to_owned),
        };
        let stream = instance.stream(&self.input, self.state.as_mut(), stream_config, cancel_token.clone());
        let output_tokens_start = self.encoding.state().tokens.len();

        let stream_state = StreamingState {
            config: config.clone(),
            cancel_token,
            encoding: &mut self.encoding,
            prefix: &mut self.prefix,
            input_has_images: !self.input.images.is_empty(),
            output_tokens_start,
            max_context_length: self.instance.max_context_length(),
            stop_token_ids: self.stop_token_ids.clone(),
            #[cfg(any(target_os = "macos", target_os = "ios"))]
            energy_measurement,

            time_start,
            time_last_token: None,
            time_prefill_start,
            time_first_token: None,
            input_energy: None,
            total_tokens_input: self.input.tokens.len(),
            cached_tokens_input,
            cached_image_extra_tokens: self.image_extra_tokens,
            image_extra_tokens: &mut self.image_extra_tokens,
            total_tokens_output: 0,
            memory_usage: None,
            metrics: stream.metrics(),
        };

        stream::unfold((stream, stream_state, false), move |(mut inner, mut state, done)| async move {
            if done {
                return None;
            }

            let event = tokio::select! {
                biased;
                // A buffered token must not be decoded or charged after cancellation.
                _ = state.cancel_token.cancelled() => {
                    let result = drain(&mut inner, CLEANUP_TIMEOUT).await
                        .and_then(|()| Self::render_output(&mut state, Some(ChatReplyFinishReason::Cancelled)));
                    return Some((result, (inner, state, true)));
                },
                event = inner.next() => event,
            };
            let Some(event) = event else {
                let reason = state.cancel_token.is_cancelled().then_some(ChatReplyFinishReason::Cancelled);
                let output = if reason.is_some() {
                    Self::render_output(&mut state, reason)
                } else {
                    match state.encoding.flush() {
                        Ok(false) => return None,
                        Ok(true) => Self::render_output(&mut state, None),
                        Err(error) => Err(ChatSessionError::backend(error)),
                    }
                };
                return Some((output, (inner, state, true)));
            };

            state.metrics = inner.metrics();
            state.memory_usage = instance.peak_memory_usage();
            let committed = matches!(
                event,
                Ok(StreamOutput::Token {
                    prefix_committed: true,
                    ..
                })
            );
            let mut output = Self::build_output(event, &mut state);
            let done = !matches!(&output, Ok(out) if out.finish_reason.is_none());
            if done {
                if committed {
                    if let Ok(out) = &output {
                        state.confirm(out);
                    }
                } else {
                    // send_input stops polling on the first terminal output. Finish
                    // cleanup here while we still own the child and the state lock.
                    state.cancel_token.cancel();
                    if let Err(error) = drain(&mut inner, CLEANUP_TIMEOUT).await
                        && output.is_ok()
                    {
                        output = Err(error);
                    }
                }
            }
            Some((output, (inner, state, done)))
        })
        .boxed()
    }

    pub fn peak_memory_usage(&self) -> Option<usize> {
        self.instance.peak_memory_usage()
    }

    async fn state_reset(&mut self) -> Result<(), ChatSessionError> {
        self.state = self.instance.state().await.map_err(ChatSessionError::from)?;
        self.image_extra_tokens = Some(0);
        Ok(())
    }

    async fn prepare_input(
        &mut self,
        messages: &[ChatMessage],
        prior: PrefixState,
    ) -> Result<usize, ChatSessionError> {
        let ordered = self.encoding.ordered_messages(messages);
        let pad = self.encoding.image_pad_token_id().map(u64::from);
        let hashes = if pad.is_some() {
            get_image_hashes(&ordered)
        } else {
            Vec::new()
        };
        let images_matched = hashes.starts_with(&self.cached_image_ids);
        let completion = match prior {
            PrefixState::Ready(reason) if images_matched => Some(reason),
            _ => None,
        };
        let cached = self.encoding.state().tokens.len();
        let ids = |tokens: &[Token]| tokens.iter().map(|t| u64::from(t.id)).collect::<Vec<_>>();
        let images = || ordered.iter().flat_map(|message| get_msg_images(message));
        let retained = if completion.is_some() {
            self.cached_image_ids.len()
        } else {
            0
        };
        let new_images = Self::stream_images(pad, images().skip(retained));
        let mut reason = if images_matched {
            PrefillReason::HistoryOrBoundary
        } else {
            PrefillReason::ImagesChanged
        };
        let suffix = self
            .encoding
            .encode_next(messages, completion, |plan| {
                let suffix = ids(plan.suffix());
                reason = PrefillReason::ImagePlaceholders;
                Self::validate_pads(pad, &suffix, new_images.len()).ok()?;
                let mut known = self.image_extra_tokens.is_some();
                let mut new_extra = 0usize;
                reason = PrefillReason::ImageSize;
                for image in &new_images {
                    match self.instance.image_token_count(image) {
                        Some(count) => new_extra = new_extra.checked_add(count.checked_sub(1)?)?,
                        None => known = false,
                    }
                }
                // Only an identical completed input can delegate unknown sizes
                // to the engine. Invalid counts and overflows always fail.
                if !known && !(completion == Some(Completion::Stop) && plan.exact_prefix()) {
                    return None;
                }
                reason = PrefillReason::ContextCapacity;
                fits_context(
                    cached,
                    suffix.len(),
                    plan.canonical_len(),
                    self.image_extra_tokens.unwrap_or(0),
                    new_extra,
                    self.instance.max_context_length(),
                )
                .then_some(suffix)
            })
            .map_err(ChatSessionError::backend)?;

        self.cached_image_ids = hashes;
        if let Some(tokens) = suffix {
            self.input = StreamInput {
                tokens,
                images: new_images,
            };
            return Ok(cached);
        }
        // Preserve newly prepared images even if capacity forced a full prefill.
        let mut all_images = Self::stream_images(pad, images().take(retained));
        all_images.extend(new_images);
        let tokens = ids(&self.encoding.state().tokens);
        Self::validate_pads(pad, &tokens, all_images.len())?;
        self.input = StreamInput {
            tokens,
            images: all_images,
        };
        if matches!(prior, PrefixState::Ready(_)) {
            let prefill = self.input.tokens.len();
            if images_matched
                && prior == PrefixState::Ready(Completion::Stop)
                && reason != PrefillReason::ContextCapacity
            {
                tracing::warn!(cached, prefill, ?prior, images_matched, ?reason, "Prefilling full chat prompt");
            } else {
                tracing::debug!(cached, prefill, ?prior, images_matched, ?reason, "Prefilling full chat prompt");
            }
            self.state_reset().await?;
        }
        Ok(0)
    }

    fn stream_images<'a>(
        pad: Option<u64>,
        images: impl Iterator<Item = &'a [u8]>,
    ) -> Vec<StreamImage> {
        if pad.is_none() {
            return Vec::new();
        }
        images.map(|bytes| StreamImage::from(bytes.to_vec())).collect()
    }

    fn validate_pads(
        pad: Option<u64>,
        tokens: &[u64],
        images: usize,
    ) -> Result<(), ChatSessionError> {
        let Some(pad) = pad else {
            return Ok(());
        };
        let pad_count = tokens.iter().filter(|&&token| token == pad).count();
        if pad_count > images {
            return Err(ChatSessionError::backend("image pad token has no matching image block"));
        }
        if pad_count < images {
            return Err(ChatSessionError::backend("image block has no matching image pad token"));
        }
        Ok(())
    }

    fn build_output(
        event: Result<StreamOutput, Error>,
        state: &mut StreamingState<'_>,
    ) -> Result<Output, ChatSessionError> {
        let now = Instant::now();
        let result = event.map_err(ChatSessionError::from)?;

        match result {
            StreamOutput::LimitReached => Self::render_output(state, Some(ChatReplyFinishReason::Length)),
            StreamOutput::Token {
                id: token,
                ..
            } => {
                if state.total_tokens_output == 0 {
                    state.time_first_token = Some(now);
                    #[cfg(any(target_os = "macos", target_os = "ios"))]
                    {
                        state.input_energy = state.energy_measurement.split()?;
                    }
                }
                state.total_tokens_output += 1;
                state.time_last_token = Some(now);

                if let Err(err) = state.encoding.decode(vec![token as TokenId]) {
                    return Err(ChatSessionError::backend(err));
                }

                let finish_reason = state.get_finish_reason(token);
                Self::render_output(state, finish_reason)
            },
        }
    }

    fn render_output(
        state: &mut StreamingState<'_>,
        finish_reason: Option<ChatReplyFinishReason>,
    ) -> Result<Output, ChatSessionError> {
        let have_finish_reason = finish_reason.is_some();
        if have_finish_reason {
            state.encoding.flush().map_err(ChatSessionError::backend)?;
        }
        let stats = state.get_stats(have_finish_reason)?;
        let Some(message) = state.encoding.state().messages.last() else {
            return Ok(Output {
                finish_reason,
                stats,
                ..Default::default()
            });
        };

        let tool_calls = message
            .content
            .iter()
            .filter_map(|block| match block {
                ChatContentBlock::ToolCall {
                    value,
                } => Some(ToolCallState::Finished(value.clone())),
                ChatContentBlock::ToolCallCandidate {
                    value,
                    ..
                } => Some(ToolCallState::Candidate(
                    // the block stores the candidate text as a JSON string document
                    serde_json::from_str::<String>(&value.json).unwrap_or_else(|_| value.json.clone()),
                )),
                _ => None,
            })
            .collect::<Vec<_>>();

        let finish_reason = if let Some(ChatReplyFinishReason::Stop) = finish_reason
            && !tool_calls.is_empty()
        {
            Some(ChatReplyFinishReason::ToolCalls)
        } else {
            finish_reason
        };

        Ok(Output {
            reasoning: message.reasoning(),
            text: message.text(),
            tool_calls,
            finish_reason,
            stats,
        })
    }

    pub fn supports_tool_calls(&self) -> bool {
        self.encoding.supports_tool_calls()
    }

    pub fn supports_multiple_tool_calls(&self) -> bool {
        self.encoding.supports_multiple_tool_calls()
    }

    pub fn sampling_defaults(&self) -> SamplingParameters {
        self.instance.sampling_defaults()
    }
}

async fn drain(
    inner: &mut (impl Stream<Item = Result<StreamOutput, Error>> + Unpin),
    budget: Duration,
) -> Result<(), ChatSessionError> {
    let start = Instant::now();
    let timer = kiban::rt::MakeSendFuture::new(kiban::time::sleep(budget));
    tokio::pin!(timer);
    let timeout = || ChatSessionError::backend("Timed out closing token stream");
    loop {
        // A stream of immediately ready events must not starve the timer.
        if start.elapsed() >= budget {
            return Err(timeout());
        }
        tokio::select! {
            _ = &mut timer => return Err(timeout()),
            event = inner.next() => match event {
                Some(Ok(_)) => continue,
                Some(Err(error)) => return Err(error.into()),
                None => return Ok(()),
            }
        }
    }
}

// Encoder lengths already include one placeholder per image. Count only
// additional physical positions, on both sides of the comparison.
fn fits_context(
    cached: usize,
    suffix: usize,
    canonical: usize,
    cached_extra: usize,
    new_extra: usize,
    limit: Option<usize>,
) -> bool {
    let Some(retained) = cached.checked_add(suffix) else {
        return false;
    };
    let Some(extra) = cached_extra.checked_add(new_extra) else {
        return false;
    };
    let Some(combined) = retained.checked_add(extra) else {
        return false;
    };
    let Some(canonical_positions) = canonical.checked_add(extra) else {
        return false;
    };
    limit.is_none_or(|limit| combined < limit || (combined == limit && canonical_positions >= limit))
}

struct StreamingState<'a> {
    config: ChatReplyConfig,
    cancel_token: CancellationToken,
    encoding: &'a mut Encoding,
    prefix: &'a mut PrefixState,
    input_has_images: bool,
    output_tokens_start: usize,
    max_context_length: Option<usize>,
    stop_token_ids: Box<[u64]>,
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    energy_measurement: EnergyMeasurement<'a>,

    time_start: Instant,
    time_last_token: Option<Instant>,
    time_prefill_start: Instant,
    time_first_token: Option<Instant>,
    input_energy: Option<ReplyEnergy>,
    total_tokens_input: usize,
    cached_tokens_input: usize,
    cached_image_extra_tokens: Option<usize>,
    image_extra_tokens: &'a mut Option<usize>,
    total_tokens_output: usize,
    memory_usage: Option<usize>,
    metrics: Option<TokenStreamMetrics>,
}

impl Drop for StreamingState<'_> {
    fn drop(&mut self) {
        *self.image_extra_tokens = self.total_image_extra();

        // Emit once per generated message, including streams stopped early.
        tracing::debug!(tokens = self.encoding.state().tokens.len() - self.output_tokens_start, "Decoded chat reply");
    }
}

impl StreamingState<'_> {
    fn input_image_extra_tokens(&self) -> Option<usize> {
        if !self.input_has_images {
            return Some(0);
        }
        self.metrics.as_ref()?.num_tokens_prefilled.checked_sub(self.total_tokens_input)
    }

    fn total_image_extra(&self) -> Option<usize> {
        self.cached_image_extra_tokens?.checked_add(self.input_image_extra_tokens()?)
    }

    fn context_full(&self) -> bool {
        self.max_context_length.is_some_and(|limit| {
            self.encoding.state().tokens.len().saturating_add(self.total_image_extra().unwrap_or(0)) >= limit
        })
    }

    fn confirm(
        &mut self,
        output: &Output,
    ) {
        if !self.encoding.decoder_clean()
            || self.cancel_token.is_cancelled()
            || self.context_full()
            || (self.max_context_length.is_some() && self.total_image_extra().is_none())
        {
            return;
        }
        *self.prefix = match output.finish_reason {
            Some(ChatReplyFinishReason::Stop | ChatReplyFinishReason::ToolCalls) => {
                PrefixState::Ready(Completion::Stop)
            },
            Some(ChatReplyFinishReason::Length) if self.config.token_limit.is_some_and(|limit| limit > 0) => {
                PrefixState::Ready(Completion::Length)
            },
            _ => PrefixState::Invalid,
        };
    }

    fn get_finish_reason(
        &self,
        token: u64,
    ) -> Option<ChatReplyFinishReason> {
        if self.cancel_token.is_cancelled() {
            Some(ChatReplyFinishReason::Cancelled)
        } else if self.stop_token_ids.contains(&token) {
            Some(ChatReplyFinishReason::Stop)
        } else if let Some(token_limit) = self.config.token_limit
            && self.total_tokens_output >= token_limit as usize
        {
            Some(ChatReplyFinishReason::Length)
        } else if self.context_full() {
            Some(ChatReplyFinishReason::ContextLimitReached)
        } else {
            None
        }
    }

    fn get_stats(
        &mut self,
        last_stat: bool,
    ) -> Result<ChatReplyStats, ChatSessionError> {
        let speculator_stats = self.metrics.as_ref().and_then(speculator_stats);
        let tokens_input = self.total_tokens_input + self.input_image_extra_tokens().unwrap_or(0);
        let tokens_input_cached = self.cached_tokens_input + self.cached_image_extra_tokens.unwrap_or(0);

        let total_duration = self.time_last_token.unwrap_or(Instant::now()).duration_since(self.time_start);
        let ttft_duration =
            self.time_first_token.map(|time_first_token| time_first_token.duration_since(self.time_prefill_start));
        let prefill_tps = ttft_duration.and_then(|duration| {
            (tokens_input > 0 && !duration.is_zero()).then_some(tokens_input as f64 / duration.as_secs_f64())
        });

        let generate_duration = if let (Some(start), Some(finish)) = (self.time_first_token, self.time_last_token) {
            Some(finish.duration_since(start))
        } else {
            None
        };
        let generate_tps = calculate_rate(self.total_tokens_output, generate_duration);

        #[cfg(any(target_os = "macos", target_os = "ios"))]
        let completed_energy = if last_stat {
            self.energy_measurement.finish()?
        } else {
            None
        };
        #[cfg(not(any(target_os = "macos", target_os = "ios")))]
        let completed_energy = None;
        let (input_energy, output_energy) = if self.time_first_token.is_some() {
            (self.input_energy.clone(), completed_energy)
        } else {
            (completed_energy, None)
        };
        Ok(ChatReplyStats {
            duration: total_duration.as_secs_f64(),
            time_to_first_token: ttft_duration.map(|time| time.as_secs_f64()),
            prefill_tokens_per_second: prefill_tps,
            generate_tokens_per_second: generate_tps,
            tokens_count_input: Some(tokens_input as u32),
            tokens_count_input_cached: Some(tokens_input_cached as u32),
            tokens_count_output: Some(self.total_tokens_output as u32),
            memory_used_bytes: last_stat.then(|| self.memory_usage.map(|bytes| bytes as i64)).flatten(),
            speculator_stats,
            input_energy,
            output_energy,
        })
    }
}

fn speculator_stats(metrics: &TokenStreamMetrics) -> Option<ChatReplySpeculatorStats> {
    let num_decode_tokens_proposed = metrics.num_tokens_proposed - metrics.num_prefill_forward_passes;
    let num_decode_tokens_accepted = metrics.num_tokens_accepted.saturating_sub(metrics.num_prefill_forward_passes);
    (num_decode_tokens_proposed > metrics.num_decode_forward_passes).then_some(ChatReplySpeculatorStats {
        tokens_per_forward_pass: num_decode_tokens_accepted as f64 / metrics.num_decode_forward_passes as f64,
        num_decode_forward_passes: metrics.num_decode_forward_passes as u32,
    })
}

fn calculate_rate(
    tokens: usize,
    duration: Option<Duration>,
) -> Option<f64> {
    if tokens < 2 {
        return None;
    }

    let duration = duration?;
    if duration.is_zero() {
        return None;
    }

    Some((tokens - 1) as f64 / duration.as_secs_f64())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn suffix_image_pads_require_uncached_image_blocks() {
        let images: [&[u8]; 2] = [b"cached", b"new"];
        let suffix = Session::stream_images(Some(42), images.iter().copied().skip(1));
        assert_eq!(suffix.len(), 1);
        assert_eq!(suffix[0].bytes(), b"new");
        assert!(Session::validate_pads(Some(42), &[7, 42], suffix.len()).is_ok());
        assert!(Session::validate_pads(Some(42), &[42], 0).is_err());
        assert!(Session::validate_pads(Some(42), &[42, 42], suffix.len()).is_err());
        assert!(Session::validate_pads(Some(42), &[7], suffix.len()).is_err());
    }

    #[test]
    fn acceptance_is_reported_only_after_speculative_proposals() {
        assert!(speculator_stats(&TokenStreamMetrics::default()).is_none());
        let metrics = TokenStreamMetrics {
            num_prefill_forward_passes: 1,
            num_decode_forward_passes: 3,
            num_tokens_proposed: 4,
            num_tokens_accepted: 4,
            ..Default::default()
        };
        assert!(speculator_stats(&metrics).is_none());
        for accepted in [4, 10] {
            let speculative = TokenStreamMetrics {
                num_tokens_proposed: 16,
                num_tokens_accepted: accepted,
                ..metrics.clone()
            };
            let stats = speculator_stats(&speculative).unwrap();
            assert_eq!(stats.tokens_per_forward_pass, (accepted - 1) as f64 / 3.0);
            assert_eq!(stats.num_decode_forward_passes, 3);
        }
    }
}

#[cfg(test)]
mod prefix_tests;
