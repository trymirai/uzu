use std::{
    iter::{once, repeat_n},
    mem,
    range::Range,
    sync::Arc,
};

use futures::executor::block_on;
use shoji::{traits::backend::chat_token::TokenStreamMetrics, types::session::vision::VisionImage};

use crate::{
    backends::common::{
        Backend, Buffer, BufferRef, CommandBuffer, CommandBufferEncoding, CommandBufferExecutable, Context, CpuBuffer,
        DeviceCapabilities, GlobalBufferCpuGpu, GpuBuffer,
        capture_matcher::{CAPTURE_MATCHER, CaptureMatcherSpan},
        gpu_types::trie::TrieNode as TrieNodeGpu,
        kernel::ContextRingUpdateKernel,
    },
    data_type::DataType,
    encodable_block::{
        batch_topology::BatchTopology,
        decoder::{DecoderEncodeOutput, DecoderError},
        mixer::attention::ATTENTION_SUFFIX_CAPACITY,
        sampling::SamplingMethod,
        vision::model::VisionEncodeError,
    },
    engine::language_model::{
        LanguageModel,
        grammar::Grammar,
        state::LanguageModelState,
        stream::{LanguageModelInput, LanguageModelStreamError, LanguageModelStreamOptions},
    },
    trie,
    utils::{
        size_for_shape::size_for_shape,
        timestamps::{CpuSpan, TimestampSender, record, wait},
    },
};

pub struct LanguageModelStream<'a, B: Backend> {
    submitter: StreamEnqueuer<'a, B>,
    job: Option<GenerationJob<B>>,
    emitting: Option<(ResolvedJob<B>, usize)>,
}

struct StreamEnqueuer<'a, B: Backend> {
    model: &'a LanguageModel<B>,
    model_state: &'a mut LanguageModelState<B>,
    options: LanguageModelStreamOptions,
    allocation_pool: Arc<B::AllocationPool>,
    context_ring: Option<B::GlobalGpuBuffer>,
    metrics: TokenStreamMetrics,
    propose_trie: bool,
}

enum GenerationJob<B: Backend> {
    Pending {
        output_norm: Option<B::ScratchBuffer>,
        output_tokens: B::GlobalGpuBuffer,
        batch_dim: BatchTopology<B>,
        input_token_ids: Option<B::GlobalGpuBuffer>,
        trie_cpu: Option<(Vec<TrieNodeGpu>, Vec<u32>)>,
        hidden_features: Box<[B::ScratchBuffer]>,
        capture_span: Option<CaptureMatcherSpan>,
        pendings: Box<[<<B as Backend>::CommandBuffer as CommandBuffer>::Pending]>,
    },
    Resolved(ResolvedJob<B>),
    Invalid,
}

struct ResolvedJob<B: Backend> {
    output_tokens: Box<[u64]>,
    output_norm_buffer: Option<B::ScratchBuffer>,
    output_tokens_buffer: B::GlobalGpuBuffer,
    batch_dim: BatchTopology<B>,
    hidden_features: Box<[B::ScratchBuffer]>,
    accepted_indices_and_input_tokens: Option<(Box<[u32]>, Box<[u64]>)>,
    capture_span: Option<CaptureMatcherSpan>,
}

impl<B: Backend> GenerationJob<B> {
    fn batch_dim(&self) -> &BatchTopology<B> {
        match self {
            Self::Pending {
                batch_dim,
                ..
            } => batch_dim,
            Self::Resolved(resolved) => &resolved.batch_dim,
            Self::Invalid => unreachable!(),
        }
    }

    fn output_tokens_buffer(&self) -> &B::GlobalGpuBuffer {
        match self {
            Self::Pending {
                output_tokens,
                ..
            } => output_tokens,
            Self::Resolved(resolved) => &resolved.output_tokens_buffer,
            Self::Invalid => unreachable!(),
        }
    }

    fn output_norm_buffer(&self) -> Option<&B::ScratchBuffer> {
        match self {
            Self::Pending {
                output_norm,
                ..
            } => output_norm.as_ref(),
            Self::Resolved(resolved) => resolved.output_norm_buffer.as_ref(),
            Self::Invalid => unreachable!(),
        }
    }

    async fn resolve(
        &mut self,
        context: &B::Context,
        grammar: Option<&mut Grammar>,
        timestamps: Option<&TimestampSender>,
    ) -> Result<&ResolvedJob<B>, LanguageModelStreamError<B>> {
        let owned = mem::replace(self, GenerationJob::Invalid);
        let resolved = match owned {
            GenerationJob::Pending {
                output_norm: output_norm_buffer,
                output_tokens: output_tokens_buffer,
                batch_dim,
                input_token_ids,
                trie_cpu,
                hidden_features,
                capture_span,
                pendings,
            } => {
                let _span = CpuSpan::start(timestamps, "resolve");
                for pending in pendings {
                    wait(pending, timestamps).await.map_err(LanguageModelStreamError::Backend)?;
                }
                let gpu_tokens =
                    context.copyout::<u32>(&output_tokens_buffer).await.map_err(LanguageModelStreamError::Backend)?;

                let mut output_tokens = gpu_tokens.iter().map(|&t| t as u64).collect::<Box<[_]>>();

                let accepted_indices_and_input_tokens = if batch_dim.full_accept() {
                    if let Some(grammar) = grammar {
                        for &token_id in &output_tokens {
                            grammar.accept_token(token_id)?
                        }
                    }
                    None
                } else {
                    let (trie_nodes, input_tokens) = match trie_cpu {
                        Some(copied) => copied,
                        None => {
                            let input_token_ids = input_token_ids.as_ref().expect("trie batch carries token ids");
                            copyout_trie(context, &batch_dim, input_token_ids).await?
                        },
                    };

                    let (accepted_token_indicies, accepted_input_token_ids, accepted_output_token_ids) =
                        trie::accept(&trie_nodes, &output_tokens, &input_tokens, grammar)?;

                    output_tokens = accepted_output_token_ids;
                    Some((accepted_token_indicies, accepted_input_token_ids))
                };

                ResolvedJob {
                    output_tokens,
                    output_norm_buffer,
                    output_tokens_buffer,
                    batch_dim,
                    hidden_features,
                    accepted_indices_and_input_tokens,
                    capture_span,
                }
            },
            GenerationJob::Resolved(resolved) => resolved,
            GenerationJob::Invalid => unreachable!(),
        };

        *self = GenerationJob::Resolved(resolved);
        let GenerationJob::Resolved(resolved) = &*self else {
            unreachable!()
        };

        Ok(resolved)
    }
}

impl<B: Backend> ResolvedJob<B> {
    /// Returns row index and id
    fn last_output_token(&self) -> (usize, u32) {
        match self.accepted_indices_and_input_tokens.as_ref() {
            Some((accepted_indices, _)) => {
                (*accepted_indices.last().unwrap() as usize, *self.output_tokens.last().unwrap() as u32)
            },
            None => (0, self.output_tokens[0] as u32),
        }
    }
}

/// Plans chunk sizes for a text segment when on-disk n-gram embeddings are present.
/// GPU prefill (~125 us/tok) is ~2.2x slower than NVMe n-gram reads (~55 us/tok at QD=64), so a
/// geometric ramp hides each subsequent chunk's SSD fetch behind the preceding chunk's GPU pass
/// while exposing only the small first chunk's read latency.
fn plan_ngram_prefill_chunks(
    total: usize,
    max_batch: usize,
) -> Vec<usize> {
    const MIN_SPLIT: usize = 512;
    const TWO_CHUNK_MAX: usize = 1600;
    const FIRST_CHUNK: usize = 256;

    if total <= MIN_SPLIT.min(max_batch) {
        return vec![total];
    }
    if total <= TWO_CHUNK_MAX.min(max_batch + max_batch * 2 / 5) {
        let second = (total * 5 / 7).min(max_batch);
        return vec![total - second, second];
    }

    let mut chunks = Vec::new();
    let mut remaining = total;
    let mut target = FIRST_CHUNK.min(max_batch);
    while remaining > 0 {
        let next_cap = (target * 11 / 5).min(max_batch);
        let take = if remaining <= target {
            remaining
        } else if remaining <= target + next_cap {
            let second = (remaining * 11 / 16).min(max_batch);
            remaining - second
        } else if remaining <= max_batch * 2 && next_cap >= max_batch {
            remaining / 2
        } else {
            target
        };
        chunks.push(take);
        remaining -= take;
        target = (take * 11 / 5).min(max_batch);
    }
    chunks
}

const HISTORICAL_CHUNK_SIZE: usize = 1024;
const INTERIOR_REBLOCK_SIZE: usize = 1536;

#[derive(Clone, Copy)]
struct InteriorReblockPlan {
    opening: usize,
    triplets: usize,
    remaining_chunks: usize,
}

impl InteriorReblockPlan {
    fn new(prefix_len: usize) -> Option<Self> {
        let remainder = prefix_len % HISTORICAL_CHUNK_SIZE;
        let opening = if remainder == 0 {
            HISTORICAL_CHUNK_SIZE
        } else {
            remainder
        };
        let interior_len = prefix_len.checked_sub(opening + 2 * HISTORICAL_CHUNK_SIZE)?;
        let triplets = interior_len / (3 * HISTORICAL_CHUNK_SIZE);
        (triplets > 0).then_some(Self {
            opening,
            triplets,
            remaining_chunks: interior_len % (3 * HISTORICAL_CHUNK_SIZE) / HISTORICAL_CHUNK_SIZE,
        })
    }

    fn last_widened_end(self) -> usize {
        self.opening + HISTORICAL_CHUNK_SIZE + self.triplets * 3 * HISTORICAL_CHUNK_SIZE
    }

    fn chunk_sizes(self) -> Vec<usize> {
        once(self.opening)
            .chain(once(HISTORICAL_CHUNK_SIZE))
            .chain(repeat_n(INTERIOR_REBLOCK_SIZE, self.triplets * 2))
            .chain(repeat_n(HISTORICAL_CHUNK_SIZE, self.remaining_chunks + 1))
            .collect()
    }
}

fn historical_chunk_sizes(
    total: usize,
    prefix_size: usize,
    reblock: Option<InteriorReblockPlan>,
) -> Vec<usize> {
    let mut sizes = if let Some(plan) = reblock {
        plan.chunk_sizes()
    } else {
        let full_chunks = prefix_size / HISTORICAL_CHUNK_SIZE;
        let first_chunk = prefix_size % HISTORICAL_CHUNK_SIZE;
        (first_chunk > 0)
            .then_some(first_chunk)
            .into_iter()
            .chain(repeat_n(HISTORICAL_CHUNK_SIZE, full_chunks))
            .collect()
    };
    debug_assert_eq!(sizes.iter().sum::<usize>(), prefix_size);
    sizes.push(total - prefix_size);
    sizes
}

fn split_tokens<'a>(
    tokens: &'a [u64],
    sizes: &[usize],
) -> Vec<&'a [u64]> {
    assert_eq!(sizes.iter().sum::<usize>(), tokens.len());
    let mut offset = 0;
    sizes
        .iter()
        .map(|&size| {
            let chunk = &tokens[offset..offset + size];
            offset += size;
            chunk
        })
        .collect()
}

fn prefill_token_chunks<'a>(
    tokens: &'a [u64],
    max_batch: usize,
    use_ngram_ramp: bool,
    historical_plan: Option<&[usize]>,
) -> Vec<&'a [u64]> {
    if tokens.is_empty() {
        return Vec::new();
    }
    if let Some(sizes) = historical_plan {
        return split_tokens(tokens, sizes);
    }
    if !use_ngram_ramp {
        return tokens.rchunks(max_batch).rev().collect();
    }
    split_tokens(tokens, &plan_ngram_prefill_chunks(tokens.len(), max_batch))
}

impl<'a, B: Backend> StreamEnqueuer<'a, B> {
    fn new(
        model: &'a LanguageModel<B>,
        model_state: &'a mut LanguageModelState<B>,
        options: LanguageModelStreamOptions,
    ) -> Result<Self, LanguageModelStreamError<B>> {
        let allocation_pool = model.engine.context.create_allocation_pool();

        let context_ring = if let Some(suffix_repetition_length) = options.sampling_method.suffix_repetition_length() {
            let mut context_ring = model
                .engine
                .context
                .create_buffer_cpu_gpu(size_for_shape(&[2 + suffix_repetition_length], DataType::U32))
                .map_err(LanguageModelStreamError::Backend)?;

            let state_tokens_range = Range::from(
                model_state.tokens.len().saturating_sub(suffix_repetition_length as usize)..model_state.tokens.len(),
            );

            context_ring.copyin(
                &once(0) // offset
                    .chain(once(state_tokens_range.iter().len() as u64)) // length
                    .chain(model_state.tokens[state_tokens_range].iter().copied()) // tokens
                    .chain(repeat_n(0, suffix_repetition_length as usize - state_tokens_range.iter().len())) // pad if not full
                    .map(|x| x as u32)
                    .collect::<Box<[_]>>(),
            );

            Some(context_ring.handoff().map_err(LanguageModelStreamError::Backend)?)
        } else {
            None
        };

        let metrics = TokenStreamMetrics::default();

        Ok(StreamEnqueuer {
            model,
            model_state,
            options,
            allocation_pool,
            context_ring,
            metrics,
            propose_trie: true,
        })
    }

    fn start_recording(
        &self,
        name: &str,
    ) -> Result<<B::CommandBuffer as CommandBuffer>::Encoding, LanguageModelStreamError<B>> {
        let command_buffer = self
            .model
            .engine
            .context
            .create_command_buffer(Some(name), Some(self.allocation_pool.clone()))
            .map_err(LanguageModelStreamError::Backend)?;
        Ok(record(command_buffer, self.options.timestamps.as_ref()))
    }

    async fn resolve_take(
        &mut self,
        mut job: GenerationJob<B>,
    ) -> Result<ResolvedJob<B>, LanguageModelStreamError<B>> {
        job.resolve(&self.model.engine.context, self.options.grammar.as_mut(), self.options.timestamps.as_ref())
            .await?;
        let GenerationJob::Resolved(resolved) = job else {
            unreachable!()
        };

        Ok(resolved)
    }

    pub fn prefill(
        &mut self,
        input: &[LanguageModelInput<'_>],
    ) -> Result<GenerationJob<B>, LanguageModelStreamError<B>> {
        let _capture_span = CAPTURE_MATCHER.capture::<B>(&self.model.engine.context, "prefill")?;
        let _span = CpuSpan::start(self.options.timestamps.as_ref(), "prefill");

        // NOTE: this is required for attention correctness (hardcoded suffix
        // capacity). This is really bad design, attention should be rewritten to
        // allow on-demand suffix length
        let use_ngram_ramp = self.model.decoder.has_ngram_embeddings();
        let historical_sizes = if use_ngram_ramp
            && self.model_state.transformer_state.context_length() == 0
            && let [LanguageModelInput::Tokens(tokens)] = input
            && tokens.len() > HISTORICAL_CHUNK_SIZE
            && let Some((speculator, state)) =
                self.model.speculator.as_ref().zip(self.model_state.speculator_state.as_ref())
            && state.context_length() == 0
        {
            let minimum_prefix = tokens.len().saturating_sub(HISTORICAL_CHUNK_SIZE);
            let skips_trailing_layers = self.model.decoder.prefill_cache_skips_trailing_layers();
            let overlap_ngram_read = !skips_trailing_layers && (1..HISTORICAL_CHUNK_SIZE / 4).contains(&minimum_prefix);
            let prefix_size = if overlap_ngram_read {
                HISTORICAL_CHUNK_SIZE / 4
            } else {
                minimum_prefix
            };
            let reblock = InteriorReblockPlan::new(prefix_size).filter(|plan| {
                speculator.skips_prefill_target_features(state, plan.last_widened_end() as u32, tokens.len() as u32)
            });
            let mut sizes = historical_chunk_sizes(tokens.len(), prefix_size, reblock);
            if let Some(plan) = reblock
                && !skips_trailing_layers
                && plan.remaining_chunks == 2
                && plan.opening >= HISTORICAL_CHUNK_SIZE / 4
                && speculator.skips_prefill_target_features(
                    state,
                    (plan.last_widened_end() + 2 * HISTORICAL_CHUNK_SIZE) as u32,
                    tokens.len() as u32,
                )
            {
                // Preserve the opener and final two chunks; widen discarded interior rows.
                sizes.remove(1);
                sizes[1 + plan.triplets * 2..][..2].fill(INTERIOR_REBLOCK_SIZE);
            }
            if !skips_trailing_layers
                && sizes.len() == 3
                && (1..HISTORICAL_CHUNK_SIZE / 4).contains(&sizes[0])
                && sizes[1] == HISTORICAL_CHUNK_SIZE
            {
                let moved = HISTORICAL_CHUNK_SIZE / 4 - sizes[0];
                sizes[0] += moved;
                sizes[1] -= moved;
            } else if !skips_trailing_layers
                && reblock.is_none()
                && sizes.len() >= 4
                && (HISTORICAL_CHUNK_SIZE * 15 / 16..HISTORICAL_CHUNK_SIZE).contains(&sizes[0])
                && sizes[1] == HISTORICAL_CHUNK_SIZE
                && speculator.skips_prefill_target_features(state, (sizes[0] + sizes[1]) as u32, tokens.len() as u32)
            {
                // Shrink the exposed first read and widen the next discarded prefix chunk.
                let moved = INTERIOR_REBLOCK_SIZE - HISTORICAL_CHUNK_SIZE;
                sizes[0] -= moved;
                sizes[1] += moved;
            }
            Some(sizes)
        } else {
            None
        };
        let batch_size = ATTENTION_SUFFIX_CAPACITY as usize;

        let mut total_input_length = 0;
        let mut max_batch_length = 0;
        let mut number_of_batches = 0;
        for &part in input {
            match part {
                LanguageModelInput::Tokens(tokens) => {
                    total_input_length += tokens.len();
                    for chunk in prefill_token_chunks(tokens, batch_size, use_ngram_ramp, historical_sizes.as_deref()) {
                        max_batch_length = max_batch_length.max(chunk.len());
                        number_of_batches += 1;
                    }
                },
                LanguageModelInput::Image {
                    image,
                    ..
                } => {
                    let vision = self.model.vision_model.as_ref().ok_or(VisionEncodeError::<B>::NoVisionEncoder)?;
                    let part_length = vision.image_token_count(image).map_err(VisionEncodeError::<B>::from)?;
                    total_input_length += part_length;
                    max_batch_length = max_batch_length.max(part_length.min(batch_size));
                    number_of_batches += part_length.div_ceil(batch_size);
                },
            }
        }

        if total_input_length == 0 {
            return Err(LanguageModelStreamError::NoSeedToken);
        }

        if self.model_state.max_context_length.is_some_and(|limit| {
            self.model_state.transformer_state.context_length() as usize + total_input_length > limit as usize
        }) {
            return Err(LanguageModelStreamError::ContextOverflow);
        }

        let mut prefill_parts = input.iter().copied().filter(|part| !matches!(part, LanguageModelInput::Tokens([])));
        let Some(LanguageModelInput::Tokens(last_tokens)) = prefill_parts.next_back() else {
            return Err(VisionEncodeError::<B>::ImageAtEnd.into());
        };

        // Only the last nonempty text chunk supplies logits for sampling.
        let mut last_chunks =
            prefill_token_chunks(last_tokens, batch_size, use_ngram_ramp, historical_sizes.as_deref());
        let mut final_chunk = last_chunks.pop().expect("last_tokens is non-empty");
        let prefill_end = self.model_state.transformer_state.context_length() + total_input_length as u32;
        let new_context_length = prefill_end - final_chunk.len() as u32;
        self.model_state
            .transformer_state
            .prepare(new_context_length, max_batch_length as u32)
            .map_err(LanguageModelStreamError::Backend)?;

        let mut command_buffer = self.start_recording("prefill")?;
        let mut pendings = Vec::with_capacity(number_of_batches);

        command_buffer.debug_point(&format!(
            "prefill at context {}, suffix {} ({} batches)",
            self.model_state.transformer_state.context_length(),
            total_input_length,
            number_of_batches
        ));

        let prefix_steps = prefill_parts
            .flat_map(|part| match part {
                LanguageModelInput::Tokens(tokens) => {
                    prefill_token_chunks(tokens, batch_size, use_ngram_ramp, historical_sizes.as_deref())
                        .into_iter()
                        .map(LanguageModelInput::Tokens)
                        .collect::<Vec<_>>()
                },
                image => vec![image],
            })
            .chain(last_chunks.into_iter().map(LanguageModelInput::Tokens));

        for step in prefix_steps {
            match step {
                LanguageModelInput::Tokens(chunk) => {
                    Self::prefill_tokens(
                        self.model,
                        self.model_state,
                        &self.options,
                        self.context_ring.as_mut(),
                        &self.allocation_pool,
                        chunk,
                        false,
                        prefill_end,
                        &mut command_buffer,
                        &mut pendings,
                    )?;
                    pendings.push(command_buffer.end_encoding().submit());
                    command_buffer = self.start_recording("prefill")?;
                },
                LanguageModelInput::Image {
                    image,
                    pad_token_id,
                } => Self::prefill_image(
                    self.model,
                    self.model_state,
                    &self.options,
                    image,
                    pad_token_id,
                    prefill_end,
                    &mut command_buffer,
                )?,
            }
        }

        if self.model.decoder.prefill_cache_skips_trailing_layers() && final_chunk.len() > 1 {
            let (prefix, last) = final_chunk.split_at(final_chunk.len() - 1);
            Self::prefill_tokens(
                self.model,
                self.model_state,
                &self.options,
                self.context_ring.as_mut(),
                &self.allocation_pool,
                prefix,
                false,
                prefill_end,
                &mut command_buffer,
                &mut pendings,
            )?;
            pendings.push(command_buffer.end_encoding().submit());
            command_buffer = self.start_recording("prefill")?;
            final_chunk = last;
        }

        let (decoder_output, token_ids) = Self::prefill_tokens(
            self.model,
            self.model_state,
            &self.options,
            self.context_ring.as_mut(),
            &self.allocation_pool,
            final_chunk,
            true,
            prefill_end,
            &mut command_buffer,
            &mut pendings,
        )?;
        let batch_dim = BatchTopology::flat(final_chunk.len() as u32);
        let logits = decoder_output.logits.unwrap();

        let seeds = if matches!(self.options.sampling_method, SamplingMethod::Stochastic { .. }) {
            Some(
                command_buffer
                    .allocate_constant_from_slice(&[self
                        .model_state
                        .prng
                        .derive(self.model_state.tokens.len() as u64 - 1)])
                    .map_err(LanguageModelStreamError::Backend)?,
            )
        } else {
            None
        };

        let bitmask = if let Some(grammar) = self.options.grammar.as_mut() {
            let mut bitmask = command_buffer
                .allocate_constant(
                    self.model.vocab_size.div_ceil(DataType::U32.size_in_bits()) * DataType::U32.size_in_bytes(),
                )
                .map_err(LanguageModelStreamError::Backend)?;

            if grammar.next_bitmask(bitmask.as_slice_mut()) {
                Some(bitmask)
            } else {
                None
            }
        } else {
            None
        };

        let output_norm = decoder_output.final_hidden.filter(|_| self.model.speculator.is_some());
        let sampled_row = batch_dim.size() - 1;
        let output_token = self
            .model
            .sampling
            .encode(
                &logits,
                seeds.as_ref(),
                bitmask.as_ref(),
                self.context_ring.as_ref(),
                Some(&token_ids),
                &batch_dim,
                (sampled_row..sampled_row + 1).into(),
                &self.options.sampling_method,
                &mut command_buffer,
            )
            .map_err(LanguageModelStreamError::Backend)?;

        if let Some(suffix_repetition_length) = self.options.sampling_method.suffix_repetition_length() {
            self.model.context_ring_update.encode(
                &token_ids,
                self.context_ring.as_mut().unwrap(),
                suffix_repetition_length,
                batch_dim.size(),
                &mut command_buffer,
            );
        }

        drop(seeds);
        drop(bitmask);
        drop(token_ids);

        self.metrics.num_prefill_forward_passes += 1;
        self.metrics.num_tokens_prefilled += total_input_length;
        self.metrics.num_tokens_proposed += 1;

        pendings.push(command_buffer.end_encoding().submit());

        Ok(GenerationJob::Pending {
            output_norm,
            output_tokens: output_token,
            batch_dim,
            input_token_ids: None,
            trie_cpu: None,
            hidden_features: decoder_output.hidden_features,
            capture_span: None,
            pendings: pendings.into_boxed_slice(),
        })
    }

    /// `target_accept_len`: `last_job`'s target accept, encoded behind the draft.
    pub async fn get_and_queue_pass(
        &mut self,
        mut last_job: GenerationJob<B>,
        target_accept_len: Option<usize>,
    ) -> Result<(ResolvedJob<B>, GenerationJob<B>), LanguageModelStreamError<B>> {
        let mut capture_span = CAPTURE_MATCHER
            .capture::<B>(&self.model.engine.context, &format!("decode:{}", self.metrics.num_decode_forward_passes))?;

        let queue_span = CpuSpan::start(self.options.timestamps.as_ref(), "queue pass");
        let round = self.metrics.num_decode_forward_passes;
        let mut command_buffer = self.start_recording(&format!("decode {round}"))?;
        let mut pendings = Vec::new();

        // Speculator pass
        let context_length =
            self.model_state.transformer_state.context_length() + target_accept_len.unwrap_or(0) as u32;
        let mut cpu_token = None;
        let mut trie_cpu = None;
        let mut tree_draft = None;
        let (batch_dim, token_ids, trie_seeds, mut speculator_pendings) = if self.propose_trie
            && let Some(speculator) = &self.model.speculator
            && let Some(shape) = speculator.make_shape(
                self.model_state.max_context_length.map(|max_context_length| max_context_length - context_length),
            ) {
            let last_batch_dim = last_job.batch_dim();

            let (target_output_norm, target_output_token) = if last_batch_dim.full_accept() {
                let norm_buffer = last_job.output_norm_buffer().unwrap();
                let token_buffer = last_job.output_tokens_buffer();
                (norm_buffer.subrange(..), token_buffer.subrange(..))
            } else {
                // TODO(perf): CPU-bubble: for `accepted_indices`, to find where the root of the
                // speculator should be (technically this is always resolved by having to wait for
                // what tokens where emitted, so the actual bubble is in `generate`)
                let resolved = last_job
                    .resolve(
                        &self.model.engine.context,
                        self.options.grammar.as_mut(),
                        self.options.timestamps.as_ref(),
                    )
                    .await?;
                let batch_dim = &resolved.batch_dim;
                let norm_buffer = resolved.output_norm_buffer.as_ref().unwrap();
                let token_buffer = &resolved.output_tokens_buffer;

                let (accepted_indices, _) = resolved.accepted_indices_and_input_tokens.as_ref().unwrap();
                cpu_token = Some(resolved.last_output_token().1);

                let row = (*accepted_indices.last().unwrap()) as usize;
                let norm_row_bytes = norm_buffer.size() / batch_dim.size() as usize;
                let token_word_bytes = DataType::U32.size_in_bytes();
                (
                    norm_buffer.subrange(row * norm_row_bytes..(row + 1) * norm_row_bytes),
                    token_buffer.subrange(row * token_word_bytes..(row + 1) * token_word_bytes),
                )
            };

            let draft = speculator.encode_draft(
                self.model_state.speculator_state.as_mut().unwrap(),
                target_output_token,
                self.model.decoder.embedding(),
                &shape,
                &mut command_buffer,
            )?;

            let draft_pending = command_buffer.end_encoding().submit();
            command_buffer = self.start_recording(&format!("decode {round} (tree)"))?;

            let proposal = speculator.propose_tree(
                &draft,
                target_output_norm,
                target_output_token,
                self.model.decoder.embedding(),
                shape,
                &self.options.sampling_method,
                &self.model_state.prng,
                &mut command_buffer,
            )?;

            tree_draft = Some(draft);
            let trie_pending = command_buffer.end_encoding().submit();
            command_buffer = self.start_recording(&format!("decode {round} (forward pass)"))?;

            (proposal.topology, proposal.token_ids, proposal.seeds, Some([draft_pending, trie_pending]))
        } else {
            let batch_dim = BatchTopology::flat(1);
            let context = command_buffer.context();
            let token_word_bytes = DataType::U32.size_in_bytes();
            let mut token_ids = context
                .create_buffer_gpu(batch_dim.size() as usize * token_word_bytes)
                .map_err(LanguageModelStreamError::Backend)?;

            let token_range = if last_job.batch_dim().full_accept() {
                0..token_word_bytes
            } else {
                // Technically a CPU-bubble, but only hit at the end of context window.
                let resolved = last_job
                    .resolve(
                        &self.model.engine.context,
                        self.options.grammar.as_mut(),
                        self.options.timestamps.as_ref(),
                    )
                    .await?;
                let (row, token) = resolved.last_output_token();
                cpu_token = Some(token);
                row * token_word_bytes..(row + 1) * token_word_bytes
            };

            command_buffer.encode_copy(last_job.output_tokens_buffer().subrange(token_range), &mut token_ids);

            (batch_dim, token_ids, None, None)
        };

        if let (Some(accept_len), GenerationJob::Resolved(resolved)) = (target_accept_len, &last_job) {
            let accepted_indices = &resolved.accepted_indices_and_input_tokens.as_ref().unwrap().0[..accept_len];
            self.model_state
                .transformer_state
                .encode_accept(&resolved.batch_dim, accepted_indices, &mut command_buffer)
                .map_err(LanguageModelStreamError::Backend)?;
        }

        // Main (verifier) forward pass
        command_buffer.debug_point(&format!(
            "decode round {} at context {} suffix {}",
            self.metrics.num_decode_forward_passes,
            context_length,
            batch_dim.size()
        ));

        self.model_state
            .transformer_state
            .prepare(context_length, batch_dim.size())
            .map_err(LanguageModelStreamError::Backend)?;

        let encode_span = CpuSpan::start(self.options.timestamps.as_ref(), "encode layers");
        let mut pass = self.model.decoder.begin(
            &token_ids,
            &batch_dim,
            Some((0..batch_dim.size()).into()),
            &mut command_buffer,
        )?;

        // The layers before the n-gram get their own command buffer, so they run during
        // the read, but we can still *encode* the rest while we're fetching rows.
        if self.model.decoder.has_pre_ngram_steps() {
            pass = self.model.decoder.encode_pre_ngram(
                pass,
                &batch_dim,
                &mut self.model_state.transformer_state,
                &mut command_buffer,
            )?;
            pendings.push(command_buffer.end_encoding().submit());
            command_buffer = self.start_recording(&format!("decode {round} (n-gram layers)"))?;
        }
        let decoder_output = self.model.decoder.finish(
            pass,
            &batch_dim,
            &mut self.model_state.transformer_state,
            &mut command_buffer,
        )?;
        drop(encode_span);

        let mut ngram_ahead = None;
        if self.model.decoder.has_ngram_embeddings()
            && let Some([draft_pending, trie_pending]) = speculator_pendings.take()
        {
            let wait_span = CpuSpan::start(self.options.timestamps.as_ref(), "wait for speculator");
            wait(draft_pending, self.options.timestamps.as_ref()).await.map_err(LanguageModelStreamError::Backend)?;
            // Read the guessed nodes' rows while the tree is built.
            if let (Some(root), Some(draft)) = (cpu_token, &tree_draft)
                && let Some((tokens, parents)) = draft
                    .guess(&self.model.engine.context, root, batch_dim.size() as usize)
                    .await
                    .map_err(LanguageModelStreamError::Backend)?
            {
                ngram_ahead = Some(self.model.decoder.start_ngram_read(
                    &mut self.model_state.transformer_state,
                    &tokens,
                    Some(&parents),
                    None,
                ));
            }
            wait(trie_pending, self.options.timestamps.as_ref()).await.map_err(LanguageModelStreamError::Backend)?;
            drop(wait_span);

            let _copyout_span = CpuSpan::start(self.options.timestamps.as_ref(), "copyout trie");
            trie_cpu = Some(copyout_trie(&*self.model.engine.context, &batch_dim, &token_ids).await?);
        }

        let mut ngram_read = None;
        if self.model.decoder.has_ngram_embeddings() {
            if let Some((nodes, tokens)) = &trie_cpu {
                // trim padding rows
                let real = nodes.iter().position(|node| node.trie_start == u32::MAX).unwrap_or(nodes.len());
                let parents = nodes[..real].iter().map(|node| node.parent).collect::<Box<[_]>>();
                let _read_span = CpuSpan::start(self.options.timestamps.as_ref(), "start n-gram read");
                ngram_read = Some(self.model.decoder.start_ngram_read(
                    &mut self.model_state.transformer_state,
                    &tokens[..real],
                    Some(&parents),
                    ngram_ahead,
                ));
            } else {
                let token = match cpu_token {
                    Some(token) => token,
                    None => {
                        last_job
                            .resolve(
                                &self.model.engine.context,
                                self.options.grammar.as_mut(),
                                self.options.timestamps.as_ref(),
                            )
                            .await?
                            .last_output_token()
                            .1
                    },
                };
                let _read_span = CpuSpan::start(self.options.timestamps.as_ref(), "start n-gram read");
                ngram_read = Some(self.model.decoder.start_ngram_read(
                    &mut self.model_state.transformer_state,
                    &[token],
                    None,
                    None,
                ));
            }
        }

        if let Some(read) = ngram_read {
            let _wait_span = CpuSpan::start(self.options.timestamps.as_ref(), "wait for n-gram rows");
            self.model
                .decoder
                .finish_ngram_read(&mut self.model_state.transformer_state, read)
                .map_err(LanguageModelStreamError::NGramEmbeddingRead)?;
        }

        if self.options.grammar.is_some() {
            pendings.push(command_buffer.end_encoding().submit());
            command_buffer = self.start_recording(&format!("decode {round} (sample and accept)"))?;

            // Not a CPU-bubble, forward pass is overlapped.
            last_job
                .resolve(&self.model.engine.context, self.options.grammar.as_mut(), self.options.timestamps.as_ref())
                .await?;
        }

        let bitmask = if let Some(grammar) = self.options.grammar.as_mut() {
            let mut bitmask = command_buffer
                .allocate_constant(
                    self.model.vocab_size.div_ceil(DataType::U32.size_in_bits())
                        * DataType::U32.size_in_bytes()
                        * batch_dim.size() as usize,
                )
                .map_err(LanguageModelStreamError::Backend)?;

            let was_filled = if batch_dim.nodes().is_some() {
                if trie_cpu.is_none()
                    && let Some(speculator_pendings) = speculator_pendings.take()
                {
                    let wait_span = CpuSpan::start(self.options.timestamps.as_ref(), "wait for speculator");
                    for pending in speculator_pendings {
                        wait(pending, self.options.timestamps.as_ref())
                            .await
                            .map_err(LanguageModelStreamError::Backend)?;
                    }
                    drop(wait_span);

                    let _copyout_span = CpuSpan::start(self.options.timestamps.as_ref(), "copyout trie");
                    trie_cpu = Some(copyout_trie(&*self.model.engine.context, &batch_dim, &token_ids).await?);
                }
                let (trie_nodes, trie_tokens) = trie_cpu.as_ref().unwrap();
                let trie_tokens = trie_tokens.iter().map(|&t| t as u64).collect::<Box<[_]>>();

                trie::fill_bitmasks(trie_nodes, &trie_tokens, bitmask.as_slice_mut(), self.model.vocab_size, grammar)
            } else {
                grammar.next_bitmask(bitmask.as_slice_mut())
            };

            was_filled.then_some(bitmask)
        } else {
            None
        };

        pendings.extend(speculator_pendings.into_iter().flatten());

        let flat_seed =
            if trie_seeds.is_none() && matches!(self.options.sampling_method, SamplingMethod::Stochastic { .. }) {
                Some(
                    command_buffer
                        .allocate_constant_from_slice(&[self.model_state.prng.derive(context_length as u64)])
                        .map_err(LanguageModelStreamError::Backend)?,
                )
            } else {
                None
            };

        let seeds = trie_seeds
            .as_ref()
            .map(|seeds| seeds as &dyn GpuBuffer<Backend = B>)
            .or_else(|| flat_seed.as_ref().map(|seed| seed as &dyn GpuBuffer<Backend = B>));

        let output_tokens = self
            .model
            .sampling
            .encode(
                &decoder_output.logits.unwrap(),
                seeds,
                bitmask.as_ref(),
                self.context_ring.as_ref(),
                Some(&token_ids),
                &batch_dim,
                (0..batch_dim.size()).into(),
                &self.options.sampling_method,
                &mut command_buffer,
            )
            .map_err(LanguageModelStreamError::Backend)?;

        drop(bitmask);

        // new job and statistics
        self.metrics.num_decode_forward_passes += 1;
        self.metrics.num_tokens_proposed += batch_dim.size() as usize;

        if batch_dim.full_accept() {
            self.model_state
                .transformer_state
                .encode_accept(&batch_dim, &(0..batch_dim.size()).collect::<Box<[u32]>>(), &mut command_buffer)
                .map_err(LanguageModelStreamError::Backend)?;

            if let Some(speculator) = self.model.speculator.as_ref() {
                let speculator_state = self.model_state.speculator_state.as_mut().unwrap();
                speculator.encode_accept(
                    speculator_state,
                    &decoder_output.hidden_features,
                    &(0..batch_dim.size()).collect::<Box<[u32]>>(),
                    None,
                    &mut command_buffer,
                )?;
            }

            if let Some(suffix_repetition_length) = self.options.sampling_method.suffix_repetition_length() {
                self.model.context_ring_update.encode(
                    &token_ids,
                    self.context_ring.as_mut().unwrap(),
                    suffix_repetition_length,
                    batch_dim.size(),
                    &mut command_buffer,
                );
            }
        }

        drop(flat_seed);

        pendings.push(command_buffer.end_encoding().submit());
        drop(queue_span);

        if batch_dim.full_accept() {
            capture_span.take();
        }

        let new_job = GenerationJob::Pending {
            output_norm: decoder_output.final_hidden.filter(|_| self.model.speculator.is_some()),
            output_tokens,
            batch_dim,
            input_token_ids: Some(token_ids),
            trie_cpu,
            hidden_features: decoder_output.hidden_features,
            capture_span,
            pendings: pendings.into_boxed_slice(),
        };

        // Return results
        // NOTE: not a CPU bubble. The next job has already been scheduled.
        let resolved_job = self.resolve_take(last_job).await?;

        Ok((resolved_job, new_job))
    }

    fn encode_accept(
        &mut self,
        resolved: &mut ResolvedJob<B>,
        accept_len: usize,
        target: bool,
    ) -> Result<Option<<<B as Backend>::CommandBuffer as CommandBuffer>::Pending>, LanguageModelStreamError<B>> {
        let batch_dim = &resolved.batch_dim;

        if batch_dim.full_accept() {
            return Ok(None);
        }

        let mut command_buffer = self.start_recording("accept")?;

        let (accepted_token_indices, accepted_input_token_ids) =
            resolved.accepted_indices_and_input_tokens.as_ref().unwrap();
        let accepted_token_indices = &accepted_token_indices[..accept_len];
        let accepted_input_token_ids = &accepted_input_token_ids[..accept_len];

        if target {
            self.model_state
                .transformer_state
                .encode_accept(batch_dim, accepted_token_indices, &mut command_buffer)
                .map_err(LanguageModelStreamError::Backend)?;
        }

        if let Some(speculator) = self.model.speculator.as_ref() {
            speculator.encode_accept(
                self.model_state.speculator_state.as_mut().unwrap(),
                &resolved.hidden_features,
                accepted_token_indices,
                None,
                &mut command_buffer,
            )?;
        }

        if let Some(suffix_repetition_length) = self.options.sampling_method.suffix_repetition_length() {
            // TODO: This can be provided by a `verify_trie` kernel.
            let accepted_input_token_ids_const = command_buffer
                .allocate_constant_from_slice(
                    &accepted_input_token_ids.iter().map(|token_id| *token_id as u32).collect::<Box<[u32]>>(),
                )
                .map_err(LanguageModelStreamError::Backend)?;

            self.model.context_ring_update.encode(
                &accepted_input_token_ids_const,
                self.context_ring.as_mut().unwrap(),
                suffix_repetition_length,
                accepted_token_indices.len() as u32,
                &mut command_buffer,
            );
            drop(accepted_input_token_ids_const);
        }

        let pending = command_buffer.end_encoding().submit();
        resolved.capture_span.take();

        Ok(Some(pending))
    }

    fn prefill_tokens(
        model: &LanguageModel<B>,
        model_state: &mut LanguageModelState<B>,
        options: &LanguageModelStreamOptions,
        context_ring: Option<&mut B::GlobalGpuBuffer>,
        allocation_pool: &Arc<B::AllocationPool>,
        tokens: &[u64],
        sample: bool,
        prefill_end: u32,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
        pendings: &mut Vec<<B::CommandBuffer as CommandBuffer>::Pending>,
    ) -> Result<(DecoderEncodeOutput<B>, B::ConstantBuffer), LanguageModelStreamError<B>> {
        let row_count = tokens.len() as u32;
        let tokens_u32 = tokens.iter().map(|&id| id as u32).collect::<Box<[_]>>();

        let encode_span = CpuSpan::start(options.timestamps.as_ref(), "encode layers");
        let mut token_ids =
            command_buffer.allocate_constant_from_slice(&tokens_u32).map_err(LanguageModelStreamError::Backend)?;
        let batch_dim = BatchTopology::prefill(row_count);
        let output_range = sample.then(|| (row_count - 1..row_count).into());
        let skip_dflash_features = !sample
            && model.speculator.as_ref().zip(model_state.speculator_state.as_ref()).is_some_and(
                |(speculator, state)| speculator.skips_prefill_target_features(state, row_count, prefill_end),
            );
        let mut pass = model.decoder.begin(&token_ids, &batch_dim, output_range, command_buffer)?;
        if skip_dflash_features {
            pass.skip_dflash_features();
        }

        // Overlap first layer (this is mostly for chunk 0, later chunks are overllaped with entire earlier chunks)
        if model.decoder.has_pre_ngram_steps() {
            pass =
                model.decoder.encode_pre_ngram(pass, &batch_dim, &mut model_state.transformer_state, command_buffer)?;
            let next = model
                .engine
                .context
                .create_command_buffer(Some("prefill (n-gram layers)"), Some(allocation_pool.clone()))
                .map_err(LanguageModelStreamError::Backend)?;
            let next = record(next, options.timestamps.as_ref());
            drop(token_ids);
            pendings.push(mem::replace(command_buffer, next).end_encoding().submit());
            token_ids =
                command_buffer.allocate_constant_from_slice(&tokens_u32).map_err(LanguageModelStreamError::Backend)?;
        }
        drop(encode_span);

        let ngram_read = model.decoder.has_ngram_embeddings().then(|| {
            let _read_span = CpuSpan::start(options.timestamps.as_ref(), "start n-gram read");
            model.decoder.start_ngram_read(&mut model_state.transformer_state, &tokens_u32, None, None)
        });

        let encode_span = CpuSpan::start(options.timestamps.as_ref(), "encode layers");
        let output = model.decoder.finish(pass, &batch_dim, &mut model_state.transformer_state, command_buffer)?;
        drop(encode_span);

        if let Some(read) = ngram_read {
            let _wait_span = CpuSpan::start(options.timestamps.as_ref(), "wait for n-gram rows");
            model
                .decoder
                .finish_ngram_read(&mut model_state.transformer_state, read)
                .map_err(LanguageModelStreamError::NGramEmbeddingRead)?;
        }

        Self::accept_prefill(model, model_state, &batch_dim, &output.hidden_features, prefill_end, command_buffer)?;
        model_state.tokens.extend_from_slice(tokens);

        if !sample && let Some(length) = options.sampling_method.suffix_repetition_length() {
            model.context_ring_update.encode(&token_ids, context_ring.unwrap(), length, row_count, command_buffer);
        }

        Ok((output, token_ids))
    }

    fn prefill_image(
        model: &LanguageModel<B>,
        model_state: &mut LanguageModelState<B>,
        options: &LanguageModelStreamOptions,
        image: &VisionImage,
        pad_token_id: u64,
        prefill_end: u32,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<(), LanguageModelStreamError<B>> {
        let vision_model = model.vision_model.as_ref().ok_or(VisionEncodeError::<B>::NoVisionEncoder)?;

        let encode_span = CpuSpan::start(options.timestamps.as_ref(), "vision encode");
        let image = vision_model.encode(image, command_buffer)?;
        drop(encode_span);

        let row_count = image.grid.cell_count();
        let row_size = image.embeddings.size() / row_count as usize;
        for start in (0..row_count).step_by(ATTENTION_SUFFIX_CAPACITY as usize) {
            let length = (row_count - start).min(ATTENTION_SUFFIX_CAPACITY);

            if model.decoder.has_ngram_embeddings() {
                let pads = vec![pad_token_id as u32; length as usize];
                model
                    .decoder
                    .prepare_ngram_rows(&mut model_state.transformer_state, &pads, None)
                    .map_err(LanguageModelStreamError::NGramEmbeddingRead)?;
            }

            let encode_span = CpuSpan::start(options.timestamps.as_ref(), "encode layers");
            let mut embedded = command_buffer
                .allocate_scratch(length as usize * row_size)
                .map_err(LanguageModelStreamError::Backend)?;
            command_buffer.encode_copy(
                image.embeddings.subrange(start as usize * row_size..(start + length) as usize * row_size),
                &mut embedded,
            );
            let batch_dim = BatchTopology::image(image.grid, start..start + length);
            let output = model
                .decoder
                .transformer()
                .encode(
                    embedded,
                    None::<&B::ScratchBuffer>,
                    &batch_dim,
                    None,
                    Some(&mut model_state.transformer_state),
                    command_buffer,
                )
                .map_err(DecoderError::from)?;
            drop(encode_span);

            Self::accept_prefill(model, model_state, &batch_dim, &output.hidden_features, prefill_end, command_buffer)?;
        }
        Ok(())
    }

    fn accept_prefill(
        model: &LanguageModel<B>,
        model_state: &mut LanguageModelState<B>,
        batch_dim: &BatchTopology<B>,
        hidden_features: &[B::ScratchBuffer],
        prefill_end: u32,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<(), LanguageModelStreamError<B>> {
        let rows = (0..batch_dim.size()).collect::<Box<[_]>>();
        model_state
            .transformer_state
            .encode_accept(batch_dim, &rows, command_buffer)
            .map_err(LanguageModelStreamError::Backend)?;
        if let Some(speculator) = model.speculator.as_ref() {
            speculator.encode_accept(
                model_state.speculator_state.as_mut().unwrap(),
                hidden_features,
                &rows,
                Some(prefill_end),
                command_buffer,
            )?;
        }
        Ok(())
    }
}

async fn copyout_trie<B: Backend>(
    context: &B::Context,
    batch_dim: &BatchTopology<B>,
    token_ids: &B::GlobalGpuBuffer,
) -> Result<(Vec<TrieNodeGpu>, Vec<u32>), LanguageModelStreamError<B>> {
    let nodes = context
        .copyout::<TrieNodeGpu>(batch_dim.nodes().expect("trie batch carries trie nodes"))
        .await
        .map_err(LanguageModelStreamError::Backend)?;
    let tokens = context.copyout::<u32>(token_ids).await.map_err(LanguageModelStreamError::Backend)?;
    Ok((nodes, tokens))
}

impl<'a, B: Backend> LanguageModelStream<'a, B> {
    pub fn new(
        model: &'a LanguageModel<B>,
        input: &[LanguageModelInput<'_>],
        model_state: &'a mut LanguageModelState<B>,
        options: LanguageModelStreamOptions,
    ) -> Result<Self, LanguageModelStreamError<B>> {
        let mut submitter = StreamEnqueuer::new(model, model_state, options)?;
        let job = submitter.prefill(input)?;

        Ok(Self {
            submitter,
            emitting: None,
            job: Some(job),
        })
    }

    pub fn closed(&self) -> bool {
        self.job.is_none() && self.emitting.is_none()
    }

    fn emit_token(&mut self) -> Option<u64> {
        let (resolved, i) = self.emitting.as_mut()?;
        if *i >= resolved.output_tokens.len() {
            return None;
        }

        let token = resolved.output_tokens[*i];
        *i += 1;

        self.submitter.model_state.tokens.push(token);
        self.submitter.metrics.num_tokens_accepted += 1;
        self.submitter.metrics.num_tokens_returned += 1;
        Some(token)
    }

    pub async fn generate(&mut self) -> Result<Option<u64>, LanguageModelStreamError<B>> {
        if let Some(token) = self.emit_token() {
            return Ok(Some(token));
        }

        if let Some(job) = self.job.take() {
            let context_full = self.submitter.model_state.max_context_length.is_some_and(|max_context_length| {
                self.submitter.model_state.transformer_state.context_length() >= max_context_length
            });

            if job.batch_dim().full_accept() && !context_full {
                let (last_job, new_job) = self.submitter.get_and_queue_pass(job, None).await?;
                self.job = Some(new_job);
                self.emitting = Some((last_job, 0));
            } else {
                let resolved = self.submitter.resolve_take(job).await?;
                self.emitting = Some((resolved, 0))
            }
        } else if let Some((mut queued, emitted_len)) = self.emitting.take() {
            let target_accept_len = (!queued.batch_dim.full_accept()).then_some(emitted_len);
            let context_full = self.submitter.model_state.max_context_length.is_some_and(|max_context_length| {
                self.submitter.model_state.transformer_state.context_length() + target_accept_len.unwrap_or(0) as u32
                    >= max_context_length
            });

            // Accepted behind the next draft, unless there is none.
            let accept_pending = self.submitter.encode_accept(&mut queued, emitted_len, context_full)?;

            let queued_pass = if !context_full {
                Some(self.submitter.get_and_queue_pass(GenerationJob::Resolved(queued), target_accept_len).await?)
            } else {
                None
            };

            // NOTE: not a CPU bubble. The next pass has already been queued behind the accept.
            if let Some(pending) = accept_pending {
                let _span = CpuSpan::start(self.submitter.options.timestamps.as_ref(), "wait for accept");
                wait(pending, self.submitter.options.timestamps.as_ref())
                    .await
                    .map_err(LanguageModelStreamError::Backend)?;
            }

            // Important to keep `last_resolved` alive
            if let Some((last_resolved, new_job)) = queued_pass {
                let resolved_new = self.submitter.resolve_take(new_job).await?;
                drop(last_resolved);
                self.emitting = Some((resolved_new, 0))
            } else {
                assert!(self.emit_token().is_none());
            }
        }

        Ok(self.emit_token())
    }

    pub fn metrics(&self) -> &TokenStreamMetrics {
        &self.submitter.metrics
    }

    pub async fn close(&mut self) -> Result<(), LanguageModelStreamError<B>> {
        if let Some((mut last_resolved, emitted_len)) = self.emitting.take() {
            let output_len = last_resolved.output_tokens.len();
            let accept_len = output_len.min(emitted_len + 1);
            let accept_pending = self.submitter.encode_accept(&mut last_resolved, accept_len, true)?;
            if let Some(pending) = accept_pending {
                wait(pending, self.submitter.options.timestamps.as_ref())
                    .await
                    .map_err(LanguageModelStreamError::Backend)?;
            }

            let context_full = self.submitter.model_state.max_context_length.is_some_and(|max_context_length| {
                self.submitter.model_state.transformer_state.context_length() >= max_context_length
            });

            // Make sure last token is accepted.
            if emitted_len == output_len && !context_full {
                // Important to keep `prev_resolved` alive
                let (prev_resolved, next_job) = match self.job.take() {
                    Some(job) => (None, job),
                    None => {
                        self.submitter.propose_trie = false;
                        let queued =
                            self.submitter.get_and_queue_pass(GenerationJob::Resolved(last_resolved), None).await;
                        self.submitter.propose_trie = true;
                        let (prev_resolved, next_job) = queued?;
                        (Some(prev_resolved), next_job)
                    },
                };
                let mut next_resolved = self.submitter.resolve_take(next_job).await?;
                drop(prev_resolved);
                let accept_pending = self.submitter.encode_accept(&mut next_resolved, 1, true)?;
                if let Some(pending) = accept_pending {
                    wait(pending, self.submitter.options.timestamps.as_ref())
                        .await
                        .map_err(LanguageModelStreamError::Backend)?;
                }
            }
        };

        if let Some(job) = self.job.take() {
            self.submitter.resolve_take(job).await?;
        }

        Ok(())
    }
}

impl<'a, B: Backend> Drop for LanguageModelStream<'a, B> {
    fn drop(&mut self) {
        if !self.closed()
            && self
                .submitter
                .model
                .engine
                .context
                .device_capabilities()
                .contains(DeviceCapabilities::GLOBAL_BUFFERS_CPU_ACCESSIBLE)
        {
            let _ = block_on(self.close());
        }
    }
}
