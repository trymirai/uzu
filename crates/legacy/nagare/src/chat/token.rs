use std::{any::Any, pin::Pin, sync::Arc, time::Duration};

use futures::{Stream, StreamExt, stream};
use hanashi::{
    Encoding as EncodingTrait,
    chat::{Encoding, EncodingConfig, hanashi::HanashiEncodingImpl},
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

pub struct Session {
    instance: Arc<dyn ChatTokenBackendInstance>,
    state: Box<dyn State>,
    encoding: Encoding,
    input: StreamInput,
    stop_token_ids: Box<[u64]>,
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    energy_recorder: EnergyRecorder,
    prefix_valid: bool,
    active_isolation_salt: Option<String>,
    hydrated_mongrelkv: Option<(Arc<dyn Any + Send + Sync>, String)>,
    cached_image_ids: Vec<ImageHash>,
    image_extra_tokens: usize,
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
            prefix_valid: true,
            active_isolation_salt: None,
            hydrated_mongrelkv: None,
            cached_image_ids: Vec::new(),
            image_extra_tokens: 0,
            _checkpoint: checkpoint,
        })
    }

    pub async fn reset(&mut self) -> Result<(), ChatSessionError> {
        self.prefix_valid = false;
        self.active_isolation_salt = None;
        self.hydrated_mongrelkv = None;
        self.encoding.reset().map_err(ChatSessionError::backend)?;
        self.state_reset().await?;
        self.cached_image_ids.clear();
        self.prefix_valid = true;
        Ok(())
    }

    pub fn active_isolation_salt(&self) -> Option<&str> {
        self.prefix_valid.then_some(self.active_isolation_salt.as_deref()).flatten()
    }

    pub fn set_standard_isolation_salt(
        &mut self,
        isolation_salt: String,
    ) {
        self.active_isolation_salt = Some(isolation_salt);
    }

    pub fn mongrelkv_validator(&self) -> crate::chat::MongrelKVValidator {
        let instance = Arc::clone(&self.instance);
        Arc::new(move |payload| instance.validate_mongrelkv(payload).map_err(|err| err.to_string()))
    }

    pub async fn hydrate_mongrelkv(
        &mut self,
        payload: Arc<dyn Any + Send + Sync>,
        isolation_salt: String,
    ) -> Result<(), ChatSessionError> {
        if let Err(err) = self.instance.hydrate_mongrelkv(self.state.as_mut(), Arc::clone(&payload)).await {
            self.prefix_valid = false;
            self.active_isolation_salt = None;
            self.hydrated_mongrelkv = None;
            return Err(ChatSessionError::from(err));
        }
        self.active_isolation_salt = Some(isolation_salt.clone());
        self.hydrated_mongrelkv = Some((payload, isolation_salt));
        Ok(())
    }

    pub async fn stream<'a>(
        &'a mut self,
        input: &'a [ChatMessage],
        config: ChatReplyConfig,
        cancel_token: CancellationToken,
    ) -> Pin<Box<dyn Stream<Item = Result<Output, ChatSessionError>> + Send + 'a>> {
        let time_start = Instant::now();

        if !self.prefix_valid {
            let prev_hydrated = self.hydrated_mongrelkv.clone();
            if let Err(error) = self.reset().await {
                return error_stream(error);
            }
            if let Some((payload, salt)) = prev_hydrated
                && let Err(error) = self.hydrate_mongrelkv(payload, salt).await
            {
                return error_stream(error);
            }
        }

        self.prefix_valid = false;
        let cached_tokens_input = match self.prepare_input(input).await {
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
            prefix_valid: &mut self.prefix_valid,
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

        stream::unfold(
            (stream, stream_state, false, false),
            move |(mut inner, mut state, terminated, tail_done)| async move {
                if tail_done {
                    return None;
                }

                while let Some(event) = inner.next().await {
                    if terminated && event.is_ok() {
                        continue;
                    }
                    state.metrics = inner.metrics();
                    state.memory_usage = instance.peak_memory_usage();
                    let token_generated = matches!(&event, Ok(StreamOutput::Token(_)));
                    let output = Self::build_output(event, &mut state);
                    if output.is_err() {
                        *state.prefix_valid = false;
                    } else if token_generated {
                        *state.prefix_valid = true;
                    }
                    let terminated = terminated || matches!(&output, Ok(out) if out.finish_reason.is_some());
                    if terminated {
                        state.cancel_token.cancel();
                    }
                    return Some((output, (inner, state, terminated, false)));
                }

                match state.encoding.flush() {
                    Err(error) => Some((Err(ChatSessionError::backend(error)), (inner, state, true, true))),
                    Ok(flushed) if !terminated && (flushed || state.cancel_token.is_cancelled()) => {
                        let finish_reason =
                            state.cancel_token.is_cancelled().then_some(ChatReplyFinishReason::Cancelled);
                        let output = Self::render_output(&mut state, finish_reason);
                        Some((output, (inner, state, true, true)))
                    },
                    _ => None,
                }
            },
        )
        .boxed()
    }

    pub fn peak_memory_usage(&self) -> Option<usize> {
        self.instance.peak_memory_usage()
    }

    async fn state_reset(&mut self) -> Result<(), ChatSessionError> {
        self.state = self.instance.state().await.map_err(ChatSessionError::from)?;
        self.active_isolation_salt = None;
        self.hydrated_mongrelkv = None;
        self.image_extra_tokens = 0;
        Ok(())
    }

    async fn prepare_input(
        &mut self,
        messages: &[ChatMessage],
    ) -> Result<usize, ChatSessionError> {
        // Every image renders to the same tokens, so the cached prefix is reusable only if its images are the same too
        let ordered = self.encoding.ordered_messages(messages);
        let image_hashes = if self.encoding.image_pad_token_id().is_some() {
            get_image_hashes(&ordered)
        } else {
            Vec::new()
        };
        let cached_images_match = image_hashes.starts_with(&self.cached_image_ids);

        let pad = self.encoding.image_pad_token_id().map(u64::from);

        let all_images: Vec<&[u8]> = ordered.iter().flat_map(|message| get_msg_images(message)).collect();
        let suffix_images = all_images.iter().copied().skip(self.cached_image_ids.len());
        let cached = self.encoding.state().tokens.clone();
        if cached_images_match
            && let Some(suffix) = self.encoding.try_append(messages).map_err(ChatSessionError::backend)?
        {
            self.input = Self::attach_images(pad, suffix_images, suffix.into_iter().map(u64::from).collect())?;
            self.cached_image_ids = image_hashes;
            return Ok(cached.len());
        }

        let rendered_ids = self.build_tokens_input(messages)?;
        let cached_ids: Vec<_> = cached.iter().map(|token| u64::from(token.id)).collect();
        if cached_images_match && rendered_ids.starts_with(&cached_ids) {
            self.input = Self::attach_images(pad, suffix_images, rendered_ids[cached_ids.len()..].to_vec())?;
            self.cached_image_ids = image_hashes;
            return Ok(cached_ids.len());
        }

        let prev_hydrated = self.hydrated_mongrelkv.clone();
        self.state_reset().await?;
        if let Some((payload, salt)) = prev_hydrated {
            self.hydrate_mongrelkv(payload, salt).await?;
        }
        if cached_images_match {
            let cached_text: String = cached.iter().map(|token| token.value.as_str()).collect();
            let rendered_text = self.encoding.state().text();
            tracing::warn!(
                "Reprefill: {}",
                describe_reprefill(&cached, &self.encoding.state().tokens, &cached_text, &rendered_text)
            );
        } else {
            tracing::warn!("Reprefill: an image in the cached prompt changed");
        }

        self.input = Self::attach_images(pad, all_images.into_iter(), rendered_ids)?;
        self.cached_image_ids = image_hashes;
        Ok(0)
    }

    fn build_tokens_input(
        &mut self,
        all_messages: &[ChatMessage],
    ) -> Result<Vec<u64>, ChatSessionError> {
        self.encoding.reset().map_err(ChatSessionError::backend)?;
        self.encoding.encode(all_messages.to_vec()).map_err(ChatSessionError::backend)?;
        let all_tokens = self.encoding.state().tokens.iter().map(|token| token.id as u64).collect::<Vec<u64>>();
        Ok(all_tokens)
    }

    fn attach_images<'a>(
        pad: Option<u64>,
        images: impl Iterator<Item = &'a [u8]>,
        tokens: Vec<u64>,
    ) -> Result<StreamInput, ChatSessionError> {
        let Some(pad) = pad else {
            return Ok(StreamInput {
                tokens,
                ..Default::default()
            });
        };

        let images: Vec<_> = images
            .map(|bytes| StreamImage {
                bytes: bytes.to_vec(),
            })
            .collect();
        let pad_count = tokens.iter().filter(|&&token| token == pad).count();
        if pad_count > images.len() {
            return Err(ChatSessionError::backend("image pad token has no matching image block"));
        }
        if pad_count < images.len() {
            return Err(ChatSessionError::backend("image block has no matching image pad token"));
        }

        Ok(StreamInput {
            tokens,
            images,
        })
    }

    fn build_output(
        event: Result<StreamOutput, Error>,
        state: &mut StreamingState<'_>,
    ) -> Result<Output, ChatSessionError> {
        let now = Instant::now();
        let result = event.map_err(ChatSessionError::from)?;

        match result {
            StreamOutput::LimitReached => Self::render_output(state, Some(ChatReplyFinishReason::Length)),
            StreamOutput::Token(token) => {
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

fn describe_reprefill(
    cached: &[Token],
    rendered: &[Token],
    cached_text: &str,
    rendered_text: &str,
) -> String {
    let text_difference = cached_text.bytes().zip(rendered_text.bytes()).take_while(|(a, b)| a == b).count();
    let token_difference = cached.iter().zip(rendered).take_while(|(a, b)| a.id == b.id).count();
    let reason = if rendered_text.starts_with(cached_text) {
        "rendered token IDs changed"
    } else if cached_text.starts_with(rendered_text) {
        "rendered prompt is shorter than cached text"
    } else {
        "rendered text changed"
    };
    let token_difference_description = if token_difference == cached.len() && token_difference == rendered.len() {
        "none (token IDs match)".to_string()
    } else {
        let describe = |token: Option<&Token>| {
            token.map_or_else(|| "<end>".to_string(), |token| format!("{} ({:?})", token.id, token.value))
        };
        format!(
            "{token_difference} (0-based), cached={}, rendered={}",
            describe(cached.get(token_difference)),
            describe(rendered.get(token_difference)),
        )
    };
    let context = |label: &str, tokens: &[Token]| {
        let start = token_difference.saturating_sub(3);
        let end = (token_difference + 4).min(tokens.len());
        let window: Vec<_> = tokens[start..end].iter().map(|token| (token.id, token.value.as_str())).collect();
        format!("{label}[{start}..{end}]={window:?}")
    };
    format!(
        "{reason}; discarding {} cached tokens, prefilling {} tokens; \
         first_text_difference_byte={text_difference} (0-based), cached_bytes={}, rendered_bytes={}; \
         first_token_difference={token_difference_description}; {}; {}",
        cached.len(),
        rendered.len(),
        cached_text.len(),
        rendered_text.len(),
        context("cached_tokens", cached),
        context("rendered_tokens", rendered),
    )
}

struct StreamingState<'a> {
    config: ChatReplyConfig,
    cancel_token: CancellationToken,
    encoding: &'a mut Encoding,
    prefix_valid: &'a mut bool,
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
    cached_image_extra_tokens: usize,
    image_extra_tokens: &'a mut usize,
    total_tokens_output: usize,
    memory_usage: Option<usize>,
    metrics: Option<TokenStreamMetrics>,
}

impl Drop for StreamingState<'_> {
    fn drop(&mut self) {
        *self.image_extra_tokens = self.cached_image_extra_tokens + self.input_image_extra_tokens();

        // Emit once per generated message, including streams stopped early.
        tracing::debug!(
            "Decoded tokens: {:?}",
            self.encoding.state().tokens[self.output_tokens_start..].iter().map(|token| token.id).collect::<Vec<_>>()
        );
    }
}

impl StreamingState<'_> {
    fn input_image_extra_tokens(&self) -> usize {
        self.metrics.as_ref().map_or(0, |metrics| metrics.num_tokens_prefilled.saturating_sub(self.total_tokens_input))
    }

    fn get_finish_reason(
        &self,
        token: u64,
    ) -> Option<ChatReplyFinishReason> {
        let tokens_count =
            self.encoding.state().tokens.len() + self.cached_image_extra_tokens + self.input_image_extra_tokens();
        if self.cancel_token.is_cancelled() {
            Some(ChatReplyFinishReason::Cancelled)
        } else if self.stop_token_ids.contains(&token) {
            Some(ChatReplyFinishReason::Stop)
        } else if let Some(token_limit) = self.config.token_limit
            && self.total_tokens_output >= token_limit as usize
        {
            Some(ChatReplyFinishReason::Length)
        } else if let Some(length) = self.max_context_length
            && tokens_count >= length
        {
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
        let tokens_input = self.total_tokens_input + self.input_image_extra_tokens();
        let tokens_input_cached = self.cached_tokens_input + self.cached_image_extra_tokens;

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
        let suffix = || images.iter().copied().skip(1);
        let input = Session::attach_images(Some(42), suffix(), vec![7, 42]).unwrap();
        assert_eq!(input.images.len(), 1);
        assert_eq!(input.images[0].bytes, b"new");
        assert!(Session::attach_images(Some(42), images.iter().copied().skip(2), vec![42]).is_err());
        assert!(Session::attach_images(Some(42), suffix(), vec![42, 42]).is_err());
        assert!(Session::attach_images(Some(42), suffix(), vec![7]).is_err());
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

    #[tokio::test]
    async fn failed_mongrelkv_turn_invalidates_salt_and_rehydrates_on_retry() {
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

        use hanashi::chat::hanashi::config::HanashiConfig;
        use shoji::traits::backend::{Instance as BaseInstance, InstanceStream, NoMetricsStream};
        use tokenizers::{
            AddedToken, Tokenizer,
            models::bpe::{BPE, Vocab},
            pre_tokenizers::byte_level::ByteLevel,
        };

        struct DummyState {
            hydrated: bool,
        }
        impl State for DummyState {}

        struct MockInstance {
            tokenizer: Arc<Tokenizer>,
            reply_token: u64,
            eos_token: u64,
            hydrate_calls: Arc<AtomicUsize>,
            fail_stream: Arc<AtomicBool>,
            fail_hydrate: Arc<AtomicBool>,
        }

        impl BaseInstance for MockInstance {
            type StreamConfig = StreamConfig;
            type StreamInput = StreamInput;
            type StreamOutput = StreamOutput;
            type StreamMetrics = Option<TokenStreamMetrics>;

            fn state(&self) -> Pin<Box<dyn Future<Output = Result<Box<dyn State>, Error>> + Send + '_>> {
                Box::pin(async {
                    Ok(Box::new(DummyState {
                        hydrated: false,
                    }) as Box<dyn State>)
                })
            }

            fn stream<'a>(
                &'a self,
                _input: &'a Self::StreamInput,
                state: &'a mut dyn State,
                _config: Self::StreamConfig,
                _cancel_token: CancellationToken,
            ) -> Pin<
                Box<
                    dyn InstanceStream<Item = Result<Self::StreamOutput, Error>, Metrics = Self::StreamMetrics>
                        + Send
                        + 'a,
                >,
            > {
                let hydrated = (state as &dyn Any).downcast_ref::<DummyState>().is_some_and(|s| s.hydrated);
                assert!(hydrated, "stream must never run cold text-only after MongrelKV hydration");
                if self.fail_stream.load(Ordering::SeqCst) {
                    return Box::pin(NoMetricsStream::new(stream::iter(vec![Err(Error::from("transient failure"))])));
                }
                Box::pin(NoMetricsStream::new(stream::iter(vec![
                    Ok(StreamOutput::Token(self.reply_token)),
                    Ok(StreamOutput::Token(self.eos_token)),
                ])))
            }

            fn peak_memory_usage(&self) -> Option<usize> {
                None
            }
        }

        impl ChatTokenBackendInstance for MockInstance {
            fn with_config(
                &self,
                _config: ChatConfig,
            ) -> Box<dyn ChatTokenBackendInstance> {
                unreachable!()
            }

            fn tokenizer(&self) -> Arc<Tokenizer> {
                Arc::clone(&self.tokenizer)
            }

            fn max_context_length(&self) -> Option<usize> {
                Some(2048)
            }

            fn stop_token_ids(&self) -> Option<Box<[u64]>> {
                Some(vec![self.eos_token].into_boxed_slice())
            }

            fn sampling_defaults(&self) -> SamplingParameters {
                SamplingParameters::default()
            }

            fn hydrate_mongrelkv<'a>(
                &'a self,
                state: &'a mut dyn State,
                _payload: Arc<dyn Any + Send + Sync>,
            ) -> Pin<Box<dyn Future<Output = Result<(), Error>> + Send + 'a>> {
                let calls = Arc::clone(&self.hydrate_calls);
                let fail = self.fail_hydrate.load(Ordering::SeqCst);
                let ds = (state as &mut dyn Any).downcast_mut::<DummyState>().unwrap();
                Box::pin(async move {
                    calls.fetch_add(1, Ordering::SeqCst);
                    if fail {
                        return Err(Error::from("rehydration failed"));
                    }
                    ds.hydrated = true;
                    Ok(())
                })
            }
        }

        let mut cfg = HanashiConfig::Qwen36.resolve().unwrap();
        let vocab: Vocab =
            ByteLevel::alphabet().into_iter().enumerate().map(|(id, c)| (c.to_string(), id as u32)).collect();
        let mut tokenizer = Tokenizer::new(BPE::builder().vocab_and_merges(vocab, vec![]).build().unwrap());
        tokenizer.with_pre_tokenizer(Some(ByteLevel::default().add_prefix_space(false)));
        tokenizer.with_decoder(Some(ByteLevel::default()));
        let mut special_tokens = cfg.parsing.framing_config().tokens;
        special_tokens.push("<bos>".into());
        tokenizer.add_special_tokens(
            &special_tokens.into_iter().map(|token| AddedToken::from(token, true)).collect::<Vec<_>>(),
        );
        tokenizer.add_tokens(
            &["system", "developer", "user", "assistant", "model", "tool"]
                .map(|role| AddedToken::from(role, false).single_word(true)),
        );
        cfg.tokens.bos_token_id = cfg.tokens.bos_token_id.map(|_| tokenizer.token_to_id("<bos>").unwrap());
        let reply_token = u64::from(tokenizer.token_to_id("A").unwrap());
        let eos_token = u64::from(tokenizer.token_to_id("<|im_end|>").unwrap());
        let tokenizer = Arc::new(tokenizer);
        let encoding = Encoding::Hanashi(
            HanashiEncodingImpl::new(
                HanashiConfig::Custom {
                    config: cfg,
                },
                Arc::clone(&tokenizer),
            )
            .unwrap(),
        );

        let hydrate_calls = Arc::new(AtomicUsize::new(0));
        let fail_stream = Arc::new(AtomicBool::new(false));
        let fail_hydrate = Arc::new(AtomicBool::new(false));
        let instance: Arc<dyn ChatTokenBackendInstance> = Arc::new(MockInstance {
            tokenizer,
            reply_token,
            eos_token,
            hydrate_calls: Arc::clone(&hydrate_calls),
            fail_stream: Arc::clone(&fail_stream),
            fail_hydrate: Arc::clone(&fail_hydrate),
        });
        let state = instance.state().await.unwrap();
        let mut session = Session {
            instance,
            state,
            encoding,
            input: StreamInput::default(),
            stop_token_ids: vec![eos_token].into_boxed_slice(),
            #[cfg(any(target_os = "macos", target_os = "ios"))]
            energy_recorder: EnergyRecorder::new(false),
            prefix_valid: true,
            active_isolation_salt: None,
            hydrated_mongrelkv: None,
            cached_image_ids: Vec::new(),
            image_extra_tokens: 0,
            _checkpoint: None,
        };

        let page: Arc<dyn Any + Send + Sync> = Arc::new(42u32);
        let salt = "mongrelkv:deadbeef".to_string();
        session.hydrate_mongrelkv(Arc::clone(&page), salt.clone()).await.unwrap();
        assert_eq!(hydrate_calls.load(Ordering::SeqCst), 1);
        assert_eq!(session.active_isolation_salt(), Some(salt.as_str()));

        // Turn 1 succeeds with hydrated state.
        let turn1 = vec![ChatMessage::user().with_text("u1".into())];
        let mut s1 = session.stream(&turn1, ChatReplyConfig::default(), CancellationToken::new()).await;
        while let Some(item) = s1.next().await {
            item.unwrap();
        }
        drop(s1);
        assert_eq!(session.active_isolation_salt(), Some(salt.as_str()));

        // Turn 2 fails before emitting a token -> prefix_valid becomes false and active_isolation_salt() MUST be None!
        fail_stream.store(true, Ordering::SeqCst);
        let turn2 = vec![
            ChatMessage::user().with_text("u1".into()),
            ChatMessage::assistant().with_text("A".into()),
            ChatMessage::user().with_text("u2".into()),
        ];
        let mut s2 = session.stream(&turn2, ChatReplyConfig::default(), CancellationToken::new()).await;
        let mut saw_err = false;
        while let Some(item) = s2.next().await {
            if item.is_err() {
                saw_err = true;
            }
        }
        drop(s2);
        assert!(saw_err, "turn 2 must fail");
        assert_eq!(session.active_isolation_salt(), None, "invalidated prefix must not expose stale isolation salt");

        // Turn 3 retries: stream() resets and MUST re-hydrate MongrelKV automatically (never cold text-only).
        let calls_before_turn3 = hydrate_calls.load(Ordering::SeqCst);
        fail_stream.store(false, Ordering::SeqCst);
        let mut s3 = session.stream(&turn2, ChatReplyConfig::default(), CancellationToken::new()).await;
        while let Some(item) = s3.next().await {
            item.unwrap();
        }
        drop(s3);
        assert_eq!(
            hydrate_calls.load(Ordering::SeqCst),
            calls_before_turn3 + 1,
            "turn 3 must re-hydrate MongrelKV page after prefix invalidation"
        );
        assert_eq!(session.active_isolation_salt(), Some(salt.as_str()));

        // Turn 4: fail stream, then fail re-hydration -> must fail closed and clear active salt.
        fail_stream.store(true, Ordering::SeqCst);
        let mut s4 = session.stream(&turn2, ChatReplyConfig::default(), CancellationToken::new()).await;
        while let Some(_item) = s4.next().await {}
        drop(s4);
        assert_eq!(session.active_isolation_salt(), None);

        fail_stream.store(false, Ordering::SeqCst);
        fail_hydrate.store(true, Ordering::SeqCst);
        let mut s5 = session.stream(&turn2, ChatReplyConfig::default(), CancellationToken::new()).await;
        let first = s5.next().await.expect("error stream yields one error");
        assert!(first.is_err(), "failed re-hydration must fail closed");
        drop(s5);
        assert_eq!(session.active_isolation_salt(), None);
    }
}
