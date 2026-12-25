use std::{collections::HashMap, io, io::Write, str::FromStr, sync::Arc, time::Instant};

use anyhow::{Context, ensure};
use futures::StreamExt;
use hanashi::{Encoding as _, chat::hanashi::HanashiEncodingImpl};
use serde_json::Value;
use tokio_util::sync::CancellationToken;
use uzu::{
    engine::{Engine, EngineConfig},
    session::chat::ChatInstanceKind,
    traits::backend::chat_token::{Instance, StreamConfig, StreamInput, TokenStreamOutput},
    types::{
        basic::{
            ReasoningEffort, SamplingMethod, SamplingSeed, ToolCall, ToolDescription, ToolFunction, ToolNamespace,
        },
        model::{ModelAccessibility, ModelSource, RegistryProvider},
        session::chat::{ChatConfig, ChatContentBlock, ChatMessage, ChatReplyConfig, ChatRole},
    },
};

use crate::{
    args::ModelConfig,
    bench::{BenchRequest, BenchResponse, BenchSampling, FinishReason, Response},
    common::InferenceEngine,
    energy::gpu_energy,
    memory::MemoryCounters,
};

pub struct UzuEngine {
    instance: Arc<dyn Instance>,
    encoding: HanashiEncodingImpl,
    stop_tokens: Box<[u64]>,
    sampling: Option<SamplingMethod>,
    speculative: bool,
}

const REASONING_LEVELS: [ReasoningEffort; 4] =
    [ReasoningEffort::Low, ReasoningEffort::Medium, ReasoningEffort::High, ReasoningEffort::XHigh];

impl UzuEngine {
    pub async fn new(config: &ModelConfig) -> anyhow::Result<Self> {
        let sampling = config.sampling.as_ref().map(get_sampling).transpose()?;
        let engine = Engine::new(EngineConfig::default()).await?;
        let listed = config.revision.as_ref().map_or(config.model.as_str(), |_| "trymirai/Muse-Glimmer-1.5-30B-S");
        let mut model = engine
            .resolve_model(listed.to_string())
            .await?
            .with_context(|| format!("Model not found: {}", config.model))?;
        if let Some(revision) = &config.revision {
            model.identifier = config.model.clone();
            model.accessibility = ModelAccessibility::OnDevice {
                source: ModelSource::Registry {
                    commit_hash: revision.clone(),
                    provider: RegistryProvider::HuggingFace,
                },
            };
        }
        ensure!(model.is_on_device(), "Uzu benchmarks require an on-device model");

        if model.is_downloadable() {
            let downloader = engine.download(&model).await?;
            while let Some(update) = downloader.next().await {
                eprint!("\r\u{001B}[2KDownload progress: {:.2}%", update.progress() * 100.0);
                io::stderr().flush()?;
            }
            eprintln!();
        }

        let encoding_config =
            serde_json::from_str(&model.encoding.as_ref().context("Model has no chat encoding")?.json)
                .context("Invalid Hanashi encoding config")?;
        let shared = engine.chat_instance(model, ChatConfig::default()).await?;
        let checkpoint = shared.checkpoint().context("An on-device model is loaded from a checkpoint")?;
        // Uzu decodes speculatively whenever the model ships a speculator.
        let speculative = checkpoint.path().join("speculator").exists();
        if let Some(specdec) = config.specdec {
            ensure!(
                specdec == speculative,
                "specdec is {specdec}, but the engine {} speculatively",
                if speculative {
                    "decodes"
                } else {
                    "does not decode"
                }
            );
        }
        let ChatInstanceKind::Token(instance) = shared.kind() else {
            anyhow::bail!("Uzu benchmarks require a token backend");
        };
        let encoding = HanashiEncodingImpl::new(encoding_config, instance.tokenizer())?;

        let stop_tokens = instance.stop_token_ids().context("Model has no stop token IDs")?;
        Ok(Self {
            instance,
            encoding,
            stop_tokens,
            sampling,
            speculative,
        })
    }

    pub fn ready(&mut self) -> anyhow::Result<Response> {
        let efforts = [ReasoningEffort::Disabled].into_iter().chain(REASONING_LEVELS);
        Ok(Response::ReadyResponse {
            specdec: self.speculative,
            supported_reasoning_efforts: efforts.filter(|effort| self.honors(*effort)).collect(),
        })
    }

    /// Whether the encoding renders the effort as no other: for a level, as no other level.
    fn honors(
        &mut self,
        effort: ReasoningEffort,
    ) -> bool {
        let mut render = |effort| self.encode(vec![ChatMessage::user().with_text(".".to_string())], effort).ok();
        let Some(prompt) = render(effort) else {
            return false;
        };
        if effort == ReasoningEffort::Disabled {
            let others = [ReasoningEffort::Default].into_iter().chain(REASONING_LEVELS);
            return others.filter_map(&mut render).any(|other| other != prompt);
        }
        let mut levels = REASONING_LEVELS.into_iter().filter(|level| *level != effort);
        levels.all(|level| render(level).as_ref() != Some(&prompt))
    }

    fn tokenize(
        &mut self,
        request: &BenchRequest,
    ) -> anyhow::Result<Vec<u64>> {
        self.encode(get_chat_messages(request)?, request.reasoning_effort)
    }

    fn encode(
        &mut self,
        mut messages: Vec<ChatMessage>,
        effort: ReasoningEffort,
    ) -> anyhow::Result<Vec<u64>> {
        if effort != ReasoningEffort::Default {
            match messages.first_mut() {
                Some(first) if first.role == (ChatRole::System {}) => *first = first.with_reasoning_effort(effort),
                _ => messages.insert(0, ChatMessage::system().with_reasoning_effort(effort)),
            }
        }
        self.encoding.reset()?;
        self.encoding.encode(messages)?;
        let tokens = self.encoding.state().tokens.iter().map(|token| u64::from(token.id)).collect();
        Ok(tokens)
    }

    async fn run_single(
        &self,
        input: &StreamInput,
        config: ChatReplyConfig,
    ) -> anyhow::Result<BenchResponse> {
        // share model weights, but give every run a fresh KV cache and sampling state.
        let mut state = self.instance.state().await.map_err(anyhow::Error::msg)?;
        let mut memory = MemoryCounters::collect()?;
        let mut output = Vec::new();
        let mut tokens_generated = 0;
        let mut metrics = None;
        let mut first_token = None;
        let mut finish_reason = FinishReason::Length;

        let energy_start = gpu_energy()?;
        let started = Instant::now();
        let config = StreamConfig {
            reply: config,
            grammar_trigger: None,
        };
        let mut stream = self.instance.stream(input, state.as_mut(), config, CancellationToken::new());
        loop {
            let Some(event) = stream.next().await else {
                break;
            };
            let TokenStreamOutput::Token(token) = event.map_err(anyhow::Error::msg)? else {
                break;
            };

            first_token.get_or_insert_with(Instant::now);
            tokens_generated += 1;
            metrics = stream.metrics();

            let current = MemoryCounters::collect()?;
            if current.graphics_total > memory.graphics_total {
                memory = current;
            }
            if self.stop_tokens.contains(&token) {
                finish_reason = FinishReason::Stop;
                break;
            }

            output.push(u32::try_from(token).context("Token ID exceeds u32")?);
        }
        let first_token = first_token.context("Generation did not return a token")?;
        let metrics = metrics.context("Generation did not return metrics")?;
        let decode_passes = metrics.num_decode_forward_passes;
        let decode_tokens_proposed = metrics.num_tokens_proposed - metrics.num_prefill_forward_passes;
        let decode_tokens_accepted = metrics.num_tokens_accepted.saturating_sub(metrics.num_prefill_forward_passes);
        let speculative = decode_tokens_proposed > decode_passes;
        drop(stream);

        let text = self.instance.tokenizer().decode(&output, false).map_err(anyhow::Error::msg)?;
        let finished = Instant::now();
        let energy_gpu = gpu_energy()? - energy_start;
        let time_to_first_token = first_token.duration_since(started).as_secs_f64();
        let decode_duration = finished.duration_since(first_token).as_secs_f64();
        Ok(BenchResponse {
            text,
            finish_reason,
            input_tokens_count: input.tokens.len(),
            output_tokens_count: tokens_generated,
            time_to_first_token,
            prefill_tps: rate(input.tokens.len(), time_to_first_token),
            decode_tps: rate(tokens_generated.saturating_sub(1), decode_duration),
            tokens_per_forward_pass: speculative.then_some(decode_tokens_accepted as f64 / decode_passes as f64),
            forwards_per_second: speculative.then_some(rate(decode_passes, decode_duration)),
            duration: finished.duration_since(started).as_secs_f64(),
            energy_gpu,
            memory_used: self.instance.peak_memory_usage().context("Uzu did not report its memory usage")? as u64,
            memory_phys_footprint: memory.phys_footprint,
            memory_resident: memory.resident_size,
            memory_graphics_total: memory.graphics_total,
        })
    }
}

impl InferenceEngine for UzuEngine {
    async fn execute(
        &mut self,
        request: &BenchRequest,
    ) -> anyhow::Result<BenchResponse> {
        let config = get_config(request, self.sampling.clone())?;
        let tokens = self.tokenize(request)?;
        ensure!(!tokens.is_empty(), "Prompt must contain at least one token");

        let context_length =
            tokens.len().checked_add(config.token_limit.unwrap_or(0) as usize).context("Context size overflow")?;
        if let Some(limit) = self.instance.max_context_length() {
            ensure!(
                context_length <= limit,
                "Prompt and generation length exceed the supported context size ({limit})"
            );
        }

        let input = StreamInput {
            tokens,
            images: Vec::new(),
        };
        self.run_single(&input, config).await
    }
}

fn get_config(
    request: &BenchRequest,
    sampling: Option<SamplingMethod>,
) -> anyhow::Result<ChatReplyConfig> {
    let max_tokens = request
        .max_output_tokens
        .filter(|count| *count != 0)
        .map(u32::try_from)
        .transpose()
        .context("max_output_tokens exceeds the Uzu API limit (u32::MAX)")?;

    let config = ChatReplyConfig::default().with_token_limit(max_tokens);
    let config = match sampling {
        Some(sampling) => config.with_sampling_method(sampling),
        None => config,
    };
    Ok(match request.seed {
        Some(seed) => config.with_sampling_seed(SamplingSeed::Custom {
            seed: seed.into(),
        }),
        None => config,
    })
}

fn get_sampling(sampling: &BenchSampling) -> anyhow::Result<SamplingMethod> {
    Ok(match sampling {
        BenchSampling::Greedy(_) => SamplingMethod::Greedy {},
        BenchSampling::Stochastic(sampling) => {
            ensure!(sampling.temp != Some(0.0), "sampling.temp cannot be 0; use sampling.greedy: true");
            ensure!(
                sampling.repetition_penalty.is_none() || sampling.suffix_repetition_length.is_some(),
                "repetition_penalty requires suffix_repetition_length"
            );
            SamplingMethod::Stochastic {
                temperature: sampling.temp.map(f64::from),
                top_k: sampling.top_k.map(i64::from),
                top_p: sampling.top_p.map(f64::from),
                min_p: sampling.min_p.map(f64::from),
                repetition_penalty: sampling.repetition_penalty.map(f64::from),
                suffix_repetition_length: sampling.suffix_repetition_length.map(i64::try_from).transpose()?,
            }
        },
    })
}

fn get_chat_messages(request: &BenchRequest) -> anyhow::Result<Vec<ChatMessage>> {
    let input = &request.messages;
    ensure!(!input.is_empty(), "messages must not be empty");

    let mut messages = Vec::new();
    let mut tool_names = HashMap::new();
    for message in input {
        let role = ChatRole::from_str(&message.role).map_err(anyhow::Error::msg)?;
        let mut converted = ChatMessage::for_role(role);
        if let Some(reasoning) = &message.reasoning_content {
            converted = converted.with_reasoning(reasoning.clone());
        }

        if let Some(identifier) = &message.tool_call_id {
            converted = converted.with_block(ChatContentBlock::ToolCallResult {
                identifier: Some(identifier.clone()),
                name: tool_names.get(identifier).cloned(),
                value: Value::String(message.content.clone().unwrap_or_default()).into(),
            });
        } else if let Some(content) = &message.content {
            converted = converted.with_text(content.clone());
        }

        for call in message.tool_calls.iter().flatten() {
            ensure!(call["type"] == "function", "Only function tool calls are supported");
            let function = &call["function"];
            let name = function["name"].as_str().context("Tool call has no function name")?.to_string();
            let arguments = match &function["arguments"] {
                Value::String(text) => serde_json::from_str(text).context("Invalid tool call arguments")?,
                value => value.clone(),
            };
            let identifier = call["id"].as_str().map(str::to_string);
            if let Some(identifier) = &identifier {
                tool_names.insert(identifier.clone(), name.clone());
            }

            converted = converted.with_tool_call(ToolCall {
                identifier,
                name,
                arguments: arguments.into(),
            });
        }
        messages.push(converted);
    }

    let mut tools = Vec::new();
    for tool in request.tools.iter().flatten() {
        let function = &tool["function"];
        tools.push(ToolDescription::Function {
            tool_function: ToolFunction {
                name: function["name"].as_str().context("Tool has no function name")?.to_string(),
                description: function["description"].as_str().unwrap_or_default().to_string(),
                parameters: function.get("parameters").filter(|value| !value.is_null()).cloned().map(Into::into),
                return_definition: None,
            },
        });
    }

    match request.tool_choice.as_ref().filter(|choice| !choice.is_null()) {
        None => {},
        Some(Value::String(mode)) if mode == "auto" => {},
        Some(Value::String(mode)) if mode == "none" => tools.clear(),
        Some(_) => anyhow::bail!("Uzu supports only auto or none for tool_choice"),
    }
    if !tools.is_empty() {
        let position =
            messages.iter().position(|message| message.role != (ChatRole::System {})).unwrap_or(messages.len());
        messages.insert(
            position,
            ChatMessage::developer().with_tool_namespaces(vec![ToolNamespace {
                name: "functions".to_string(),
                description: None,
                tools,
            }]),
        );
    }

    Ok(messages)
}

fn rate(
    count: usize,
    duration: f64,
) -> f64 {
    if duration > 0.0 {
        count as f64 / duration
    } else {
        0.0
    }
}
