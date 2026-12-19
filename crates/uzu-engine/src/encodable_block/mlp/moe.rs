use std::{
    pin::pin,
    sync::Arc,
    task::{Poll, Waker},
};

use parking_lot::Mutex;
use thiserror::Error;

use crate::{
    backends::{
        Backend,
        common::{
            CommandBufferEncoding, Context, CpuBuffer, Encoder, GlobalBufferCpuGpu, Kernels,
            gpu_types::{
                activation_type::ActivationType,
                hadamard_order::HADAMARD_TRANSFORM_BLOCK_SIZE,
                moe::{MoeExpertFormat, MoeRoutingMode, MoeWeights},
            },
            kernel::{
                activation_transform::MAX_HADAMARD_BLOCK_SIZE,
                matmul::TailBitingEncoding,
                moe::{MoeExpertActivation, MoeExpertConfig, MoeKernel, MoeProjectionConfig, MoeTreeSet},
            },
        },
    },
    config::{
        activation::AnyActivation,
        mlp::{
            mixture_of_experts::MixtureOfExpertsConfig,
            routing_function::{AnyRoutingFunction, sigmoid_routing::RoutingBias},
        },
        weight_matrix::{
            AnyWeightMatrixSpec, Layout,
            full_precision_spec::FullPrecisionSpec,
            hybrid_spec::{
                AnyIncoherenceProcessorSpec, HadamardSpec, HybridSpec, IncoherenceProcessingMode, PackedHadamardSpec,
            },
            int_spec::IntSpec,
            microfloat_spec::{MicrofloatScaleMode, MicrofloatSpec},
            tail_biting_trellis::TailBitingTrellisSpec,
        },
    },
    data_type::DataType,
    encodable_block::{
        linear::InputRhtParameters,
        mlp::{Mlp, MlpEncodeError, MlpTreeSet},
        signs::{pack_signs, sign_buffer},
        weight_matrix::WeightMatrixError,
    },
    safetensors::{ParameterLoaderError, ParameterTree},
};

#[derive(Debug, Error)]
pub enum MoeMlpNewError<B: Backend> {
    #[error("MoE expert projection biases are unsupported (has_up_biases={up}, has_down_biases={down})")]
    ExpertProjectionBiases {
        up: bool,
        down: bool,
    },
    #[error("Backend error: {0}")]
    Backend(#[source] B::Error),
    #[error("Parameter loader error: {0}")]
    ParameterLoader(#[from] ParameterLoaderError<B>),
    #[error("Weight matrix error: {0}")]
    WeightMatrix(#[from] WeightMatrixError<B>),
}

fn h32_quantization(
    spec: &AnyWeightMatrixSpec,
    mode: IncoherenceProcessingMode,
) -> Option<&AnyWeightMatrixSpec> {
    match spec {
        AnyWeightMatrixSpec::HybridSpec(HybridSpec {
            quantization_spec,
            incoherence_spec:
                Some(AnyIncoherenceProcessorSpec::HadamardSpec(HadamardSpec {
                    block_size: HADAMARD_TRANSFORM_BLOCK_SIZE,
                    processing_mode,
                    ..
                })),
            ..
        }) if *processing_mode == mode => Some(quantization_spec),
        _ => None,
    }
}

fn h128_tail_biting_spec(spec: &AnyWeightMatrixSpec) -> Option<&TailBitingTrellisSpec> {
    match spec {
        AnyWeightMatrixSpec::HybridSpec(HybridSpec {
            quantization_spec,
            incoherence_spec:
                Some(AnyIncoherenceProcessorSpec::PackedHadamardSpec(PackedHadamardSpec {
                    block_size: MAX_HADAMARD_BLOCK_SIZE,
                    processing_mode: IncoherenceProcessingMode::InputOutput,
                    ..
                })),
            ..
        }) => match &**quantization_spec {
            AnyWeightMatrixSpec::TailBitingTrellisSpec(tail_biting) => Some(tail_biting),
            _ => None,
        },
        _ => None,
    }
}

async fn load_bf16_projection<B: Backend>(
    name: &str,
    weights: ParameterTree<'_, B>,
    shape: [u32; 2],
    input_signs: Option<&[i32]>,
) -> Result<B::GlobalGpuBuffer, MoeMlpNewError<B>> {
    let spec = weights.metadata::<AnyWeightMatrixSpec>("spec")?;
    let inner = match input_signs {
        Some(_) => h32_quantization(&spec, IncoherenceProcessingMode::Input),
        None => Some(&spec),
    };
    if !matches!(
        inner,
        Some(AnyWeightMatrixSpec::FullPrecisionSpec(FullPrecisionSpec {
            layout: Layout::OutputInput,
            ..
        }))
    ) {
        return Err(WeightMatrixError::UnsupportedConfiguration(format!(
            "{name} must be output_input BF16 in the same input basis as the expert up projections, got {spec:?}"
        ))
        .into());
    }
    let weights = if let Some(expected) = input_signs {
        let signs = weights.read_slice::<i32>("incoherence_signs.input_signs", &[shape[1]]).await?;
        if signs.as_ref() != expected {
            return Err(WeightMatrixError::UnsupportedConfiguration(format!(
                "{name} input signs differ from the expert up projections"
            ))
            .into());
        }
        weights.subtree("quantized")
    } else {
        weights
    };
    Ok(weights.read_buffer("weights", &shape, DataType::BF16).await?)
}

fn is_u4_spec(spec: &AnyWeightMatrixSpec) -> bool {
    matches!(
        spec,
        AnyWeightMatrixSpec::IntSpec(IntSpec {
            bits: 4,
            group_size: 64,
            is_symmetric: false,
            layout: Layout::OutputInput,
            ..
        })
    )
}

fn upload_u32_slice<B: Backend>(
    context: &B::Context,
    values: &[u32],
) -> Result<B::GlobalGpuBuffer, MoeMlpNewError<B>> {
    let mut staging = context.create_buffer_cpu_gpu(size_of_val(values)).map_err(MoeMlpNewError::Backend)?;
    staging.copyin(values);
    staging.handoff().map_err(MoeMlpNewError::Backend)
}

fn check_common_rows<T: Copy + Eq, B: Backend>(
    rows: &[T],
    row_len: usize,
    expected: &mut Option<Box<[T]>>,
    label: &str,
) -> Result<(), MoeMlpNewError<B>> {
    let reference = expected.get_or_insert_with(|| rows[..row_len].into());
    if !rows.chunks_exact(row_len).all(|row| row == &**reference) {
        return Err(
            WeightMatrixError::UnsupportedConfiguration(format!("{label} must be identical across experts")).into()
        );
    }
    Ok(())
}

struct ExpertProjection<B: Backend> {
    weights: B::GlobalGpuBuffer,
    scales: B::GlobalGpuBuffer,
    zero_points: Option<B::GlobalGpuBuffer>,
    global_scales: Option<B::GlobalGpuBuffer>,
}

impl<B: Backend> ExpertProjection<B> {
    async fn load(
        tree: &ParameterTree<'_, B>,
        experts: u32,
        rows: u32,
        cols: u32,
        name: &str,
    ) -> Result<(Self, Box<[MoeProjectionConfig]>), MoeMlpNewError<B>> {
        let unsupported =
            |what: String| -> MoeMlpNewError<B> { WeightMatrixError::UnsupportedConfiguration(what).into() };
        let spec = tree.metadata::<AnyWeightMatrixSpec>("spec")?;
        if h32_quantization(&spec, IncoherenceProcessingMode::InputOutput).is_some_and(is_u4_spec) {
            let q = tree.subtree("quantized");
            let groups = cols.div_ceil(64);
            let padded = rows.next_multiple_of(4);
            return Ok((
                Self {
                    weights: q.read_buffer("weights", &[experts, rows, cols / 2], DataType::U8).await?,
                    scales: q.read_buffer("scales", &[experts, groups, padded], DataType::BF16).await?,
                    zero_points: Some(
                        q.read_buffer("zero_points", &[experts, groups, padded / 2], DataType::U8).await?,
                    ),
                    global_scales: None,
                },
                vec![MoeProjectionConfig::MiraiM; experts as usize].into_boxed_slice(),
            ));
        }
        if let Some(tb) = h128_tail_biting_spec(&spec) {
            if !rows.is_multiple_of(MAX_HADAMARD_BLOCK_SIZE) || !cols.is_multiple_of(MAX_HADAMARD_BLOCK_SIZE) {
                return Err(unsupported(format!(
                    "{name}: tail-biting experts require {MAX_HADAMARD_BLOCK_SIZE}-aligned dimensions, got {rows}x{cols}"
                )));
            }
            if tb.bits_per_weight.len() != experts as usize || tb.code_scales.len() != experts as usize {
                return Err(unsupported(format!(
                    "{name}: expected {experts} tail-biting rates/scales, got {}/{}",
                    tb.bits_per_weight.len(),
                    tb.code_scales.len()
                )));
            }
            let mut configs = Vec::with_capacity(experts as usize);
            let mut total_words = 0u32;
            for (&bits, &code_scale) in tb.bits_per_weight.iter().zip(&tb.code_scales) {
                let encoding = TailBitingEncoding::new(bits, code_scale)
                    .ok_or_else(|| unsupported(format!("{name}: unsupported tail-biting rate {bits}")))?;
                total_words = total_words
                    .checked_add(encoding.layout.code_words(rows, cols))
                    .ok_or_else(|| unsupported(format!("{name}: tail-biting code words overflow u32")))?;
                configs.push(MoeProjectionConfig::MiraiS(encoding));
            }
            let q = tree.subtree("quantized");
            return Ok((
                Self {
                    weights: q.read_buffer("codes", &[total_words], DataType::U32).await?,
                    scales: q.read_buffer("row_scales", &[experts, rows], DataType::F16).await?,
                    zero_points: None,
                    global_scales: None,
                },
                configs.into_boxed_slice(),
            ));
        }
        if matches!(
            spec,
            AnyWeightMatrixSpec::MicrofloatSpec(MicrofloatSpec {
                bits: 4,
                group_size: 16,
                scale_mode: MicrofloatScaleMode::Nvfp4,
                layout: Layout::OutputInput,
                ..
            })
        ) {
            return Ok((
                Self {
                    weights: tree.read_buffer("weights", &[experts, rows, cols / 2], DataType::U8).await?,
                    scales: tree.read_buffer("scales", &[experts, rows, cols / 16], DataType::F8E4M3).await?,
                    zero_points: None,
                    global_scales: Some(tree.read_buffer("global_scale", &[experts], DataType::F32).await?),
                },
                vec![MoeProjectionConfig::Nvfp4; experts as usize].into_boxed_slice(),
            ));
        }
        Err(unsupported(format!("{name}: {spec:?}")))
    }
}

struct PerExpertSigns {
    up_output: Box<[u32]>,
    down_input: Box<[u32]>,
    down_output: Box<[u32]>,
}

struct ExpertBuffers<B: Backend> {
    up: ExpertProjection<B>,
    down: ExpertProjection<B>,
}

struct CommonExpertSigns {
    up_input: Option<Box<[i32]>>,
    up_output: Option<Box<[i32]>>,
    down_input: Option<Box<[i32]>>,
    down_output: Option<Box<[i32]>>,
    tail_biting_up_input: Option<Box<[u32]>>,
}

async fn load_experts<B: Backend>(
    tree: &ParameterTree<'_, B>,
    num_experts: u32,
    model_dimension: u32,
    hidden_dimension: u32,
    common_signs: &mut CommonExpertSigns,
    name: &str,
) -> Result<(ExpertBuffers<B>, Box<[MoeExpertConfig]>, Option<PerExpertSigns>), MoeMlpNewError<B>> {
    let up_tree = tree.subtree("up_projection").subtree("weights");
    let down_tree = tree.subtree("down_projection").subtree("weights");
    let up_dim = 2 * hidden_dimension;
    let (up, up_configs) =
        ExpertProjection::load(&up_tree, num_experts, up_dim, model_dimension, &format!("{name}.up_projection"))
            .await?;
    let (down, down_configs) = ExpertProjection::load(
        &down_tree,
        num_experts,
        model_dimension,
        hidden_dimension,
        &format!("{name}.down_projection"),
    )
    .await?;
    let configs: Box<[MoeExpertConfig]> = up_configs
        .iter()
        .zip(down_configs.iter())
        .map(|(&up, &down)| MoeExpertConfig {
            up,
            down,
        })
        .collect();
    let format = MoeExpertConfig::uniform_format(&[], &configs)
        .ok_or_else(|| WeightMatrixError::UnsupportedConfiguration(format!("{name} has mixed expert formats")))?;
    let per_expert_signs = match format {
        MoeExpertFormat::MiraiM => {
            for (weights, field, shape, target) in [
                (&up_tree, "incoherence_signs.input_signs", vec![model_dimension], &mut common_signs.up_input),
                (&up_tree, "incoherence_signs.output_signs", vec![num_experts, up_dim], &mut common_signs.up_output),
                (&down_tree, "incoherence_signs.input_signs", vec![hidden_dimension], &mut common_signs.down_input),
                (
                    &down_tree,
                    "incoherence_signs.output_signs",
                    vec![num_experts, model_dimension],
                    &mut common_signs.down_output,
                ),
            ] {
                let rows = weights.read_slice::<i32>(field, &shape).await?;
                check_common_rows::<i32, B>(
                    &rows,
                    *shape.last().unwrap() as usize,
                    target,
                    &format!("{name}.{field}"),
                )?;
            }
            None
        },
        MoeExpertFormat::MiraiS => {
            let up_in = up_tree
                .read_slice::<u32>("incoherence_signs.input_signs", &[num_experts, model_dimension / 32])
                .await?;
            check_common_rows::<u32, B>(
                &up_in,
                (model_dimension / 32) as usize,
                &mut common_signs.tail_biting_up_input,
                &format!("{name}.up_projection.incoherence_signs.input_signs"),
            )?;
            Some(PerExpertSigns {
                up_output: up_tree
                    .read_slice::<u32>("incoherence_signs.output_signs", &[num_experts, up_dim / 32])
                    .await?,
                down_input: down_tree
                    .read_slice::<u32>("incoherence_signs.input_signs", &[num_experts, hidden_dimension / 32])
                    .await?,
                down_output: down_tree
                    .read_slice::<u32>("incoherence_signs.output_signs", &[num_experts, model_dimension / 32])
                    .await?,
            })
        },
        MoeExpertFormat::Nvfp4 => None,
    };
    Ok((
        ExpertBuffers {
            up,
            down,
        },
        configs,
        per_expert_signs,
    ))
}

pub struct MoeMlp<B: Backend> {
    model_dim: u32,
    kernel: <B::Kernels as Kernels<B>>::MoeKernel,
    router_weights: B::GlobalGpuBuffer,
    router_bias: Option<B::GlobalGpuBuffer>,
    expert_bias: Option<B::GlobalGpuBuffer>,
    gate_weights: Option<B::GlobalGpuBuffer>,
    routed: ExpertBuffers<B>,
    shared: Option<ExpertBuffers<B>>,
    up_input_signs: Option<B::GlobalGpuBuffer>,
    up_output_signs: Option<B::GlobalGpuBuffer>,
    down_input_signs: Option<B::GlobalGpuBuffer>,
    down_output_signs: Option<B::GlobalGpuBuffer>,
    /// The tree expert rule's counters (see [`Mlp::tree_set_stats`]).
    tree_set_stats: Mutex<B::GlobalGpuBuffer>,
}

impl<B: Backend> MoeMlp<B> {
    pub async fn new(
        model_dimension: u32,
        config: &MixtureOfExpertsConfig,
        parameter_tree: &ParameterTree<'_, B>,
        context: &B::Context,
    ) -> Result<(Self, Option<InputRhtParameters<B>>), MoeMlpNewError<B>> {
        let hidden_dimension = config.expert_hidden_dim;
        let expert = &config.expert_config;
        if expert.has_up_biases || expert.has_down_biases {
            return Err(MoeMlpNewError::ExpertProjectionBiases {
                up: expert.has_up_biases,
                down: expert.has_down_biases,
            });
        }

        let (act_type, gate_soft_cap) = match &expert.activation {
            AnyActivation::SiLU(silu) => (ActivationType::SILU, silu.soft_cap),
            other => (other.act_type(), None),
        };
        let activation = MoeExpertActivation {
            act_type,
            alpha: expert.activation.alpha(),
            gate_clipping: expert.gate_clipping.into_pair(),
            up_clipping: expert.up_clipping.into_pair(),
            gate_soft_cap,
            up_soft_cap: expert.up_soft_cap,
        };

        let (routing_mode, has_expert_bias, weight_scale) = match &config.routing_function {
            AnyRoutingFunction::SoftmaxRouting(_) => (MoeRoutingMode::Softmax, false, 1.0),
            AnyRoutingFunction::SigmoidRouting(routing) => {
                let mode = match routing.bias_mode {
                    None => MoeRoutingMode::Sigmoid,
                    Some(RoutingBias::Gating) => MoeRoutingMode::SigmoidBiasGating,
                    Some(RoutingBias::Weights) => MoeRoutingMode::SigmoidBiasWeights,
                    Some(RoutingBias::Both) => MoeRoutingMode::SigmoidBiasBoth,
                };
                (mode, routing.bias_mode.is_some(), routing.weight_scale)
            },
        };
        let num_routed = config.num_routed_total_experts;
        let num_shared = config.num_shared_experts;
        let has_shared_gate = config.gate_config.is_some();

        let mut common_signs = CommonExpertSigns {
            up_input: None,
            up_output: None,
            down_input: None,
            down_output: None,
            tail_biting_up_input: None,
        };
        let (mut routed, routed_configs, routed_signs) = load_experts(
            &parameter_tree.subtree("routed_experts"),
            num_routed,
            model_dimension,
            hidden_dimension,
            &mut common_signs,
            "routed_experts",
        )
        .await?;
        let (mut shared, shared_configs, shared_signs) = if num_shared > 0 {
            let (buffers, configs, signs) = load_experts(
                &parameter_tree.subtree("shared_experts"),
                num_shared,
                model_dimension,
                hidden_dimension,
                &mut common_signs,
                "shared_experts",
            )
            .await?;
            (Some(buffers), configs, signs)
        } else {
            (None, Box::from([]), None)
        };

        let expert_format = MoeExpertConfig::uniform_format(&shared_configs, &routed_configs).ok_or_else(|| {
            WeightMatrixError::UnsupportedConfiguration("Routed and shared expert formats differ".into())
        })?;
        let upload_i32 = |signs: &[i32]| sign_buffer::<B>(context, &pack_signs(signs)).map_err(MoeMlpNewError::Backend);
        let upload_u32 = |signs: &[u32]| sign_buffer::<B>(context, signs).map_err(MoeMlpNewError::Backend);
        let (up_input_signs, up_output_signs, down_input_signs, down_output_signs) = match expert_format {
            MoeExpertFormat::MiraiM => (
                None,
                common_signs.up_output.as_deref().map(upload_i32).transpose()?,
                common_signs.down_input.as_deref().map(upload_i32).transpose()?,
                common_signs.down_output.as_deref().map(upload_i32).transpose()?,
            ),
            MoeExpertFormat::MiraiS => {
                let routed_signs = routed_signs.as_ref().expect("MiraiS routed experts always carry signs");
                let join = |shared: Option<&[u32]>, routed: &[u32]| -> Result<B::GlobalGpuBuffer, MoeMlpNewError<B>> {
                    let mut combined = Vec::with_capacity(shared.map_or(0, <[u32]>::len) + routed.len());
                    if let Some(shared) = shared {
                        combined.extend_from_slice(shared);
                    }
                    combined.extend_from_slice(routed);
                    upload_u32(&combined)
                };
                (
                    common_signs.tail_biting_up_input.as_deref().map(upload_u32).transpose()?,
                    Some(join(shared_signs.as_ref().map(|s| &*s.up_output), &routed_signs.up_output)?),
                    Some(join(shared_signs.as_ref().map(|s| &*s.down_input), &routed_signs.down_input)?),
                    Some(join(shared_signs.as_ref().map(|s| &*s.down_output), &routed_signs.down_output)?),
                )
            },
            MoeExpertFormat::Nvfp4 => (None, None, None, None),
        };

        let router_tree = parameter_tree.subtree("router");
        let input_signs = common_signs.up_input.as_deref();
        let mut router_weights =
            load_bf16_projection("router", router_tree.subtree("weights"), [num_routed, model_dimension], input_signs)
                .await?;
        let router_bias = if config.router_has_biases {
            Some(router_tree.read_buffer("biases", &[num_routed], DataType::BF16).await?)
        } else {
            None
        };
        let expert_bias = if has_expert_bias {
            Some(parameter_tree.read_buffer("expert_bias", &[num_routed], DataType::F32).await?)
        } else {
            None
        };

        let gate_weights = if has_shared_gate {
            Some(
                load_bf16_projection(
                    "shared expert gate",
                    parameter_tree.subtree("gate").subtree("weights"),
                    [1, model_dimension],
                    input_signs,
                )
                .await?,
            )
        } else {
            None
        };
        let fused_input_rht =
            input_signs.map(upload_i32).transpose()?.map(|buffer| InputRhtParameters::h32(Arc::new(buffer)));

        let kernel = <B::Kernels as Kernels<B>>::MoeKernel::new(
            context,
            model_dimension,
            hidden_dimension,
            &shared_configs,
            &routed_configs,
            config.num_routed_active_experts,
            has_shared_gate,
            config.router_has_biases,
            routing_mode,
            weight_scale,
            activation,
        )
        .map_err(MoeMlpNewError::Backend)?;

        let (shared_up, shared_down) = match shared.as_mut() {
            Some(s) => (Some(&mut s.up.weights), Some(&mut s.down.weights)),
            None => (None, None),
        };
        kernel
            .prepare_weights(
                &mut router_weights,
                &mut routed.up.weights,
                &mut routed.down.weights,
                shared_up,
                shared_down,
                context,
            )
            .await
            .map_err(MoeMlpNewError::Backend)?;

        let tree_set_stats = Mutex::new(upload_u32_slice::<B>(context, &[0; 4])?);

        Ok((
            Self {
                model_dim: model_dimension,
                kernel,
                router_weights,
                router_bias,
                expert_bias,
                gate_weights,
                routed,
                shared,
                up_input_signs,
                up_output_signs,
                down_input_signs,
                down_output_signs,
                tree_set_stats,
            },
            fused_input_rht,
        ))
    }
}

impl<B: Backend> Mlp<B> for MoeMlp<B> {
    fn encode(
        &self,
        input: B::ScratchBuffer,
        batch_dim: u32,
        command_buffer: &mut Encoder<B>,
    ) -> Result<B::ScratchBuffer, MlpEncodeError<B>> {
        self.encode_tree_set(input, batch_dim, None, command_buffer)
    }

    fn tree_set_stats(
        &self,
        context: &B::Context,
    ) -> Option<[u32; 4]> {
        let stats = self.tree_set_stats.lock();
        // Reading back a buffer the CPU shares completes on the first poll.
        let mut read = pin!(context.copyout::<u32>(&*stats));
        match read.as_mut().poll(&mut std::task::Context::from_waker(Waker::noop())) {
            Poll::Ready(Ok(values)) => values.try_into().ok(),
            Poll::Ready(Err(_)) | Poll::Pending => None,
        }
    }

    fn encode_tree_set(
        &self,
        input: B::ScratchBuffer,
        batch_dim: u32,
        tree_set: Option<MlpTreeSet<'_, B>>,
        command_buffer: &mut Encoder<B>,
    ) -> Result<B::ScratchBuffer, MlpEncodeError<B>> {
        let mut output = command_buffer
            .allocate_scratch_for_shape(&[batch_dim, self.model_dim], DataType::BF16)
            .map_err(MlpEncodeError::Backend)?;
        let mut stats = tree_set.as_ref().map(|_| self.tree_set_stats.lock());

        self.kernel
            .encode_tree_set(
                &input,
                MoeWeights {
                    router_weights: &self.router_weights,
                    router_bias: self.router_bias.as_ref(),
                    expert_bias: self.expert_bias.as_ref(),
                    gate_weights: self.gate_weights.as_ref(),
                    routed_up_weights: &self.routed.up.weights,
                    routed_up_scales: &self.routed.up.scales,
                    routed_up_zero_points: self.routed.up.zero_points.as_ref(),
                    routed_up_global_scales: self.routed.up.global_scales.as_ref(),
                    routed_down_weights: &self.routed.down.weights,
                    routed_down_scales: &self.routed.down.scales,
                    routed_down_zero_points: self.routed.down.zero_points.as_ref(),
                    routed_down_global_scales: self.routed.down.global_scales.as_ref(),
                    shared_up_weights: self.shared.as_ref().map(|s| &s.up.weights),
                    shared_up_scales: self.shared.as_ref().map(|s| &s.up.scales),
                    shared_up_zero_points: self.shared.as_ref().and_then(|s| s.up.zero_points.as_ref()),
                    shared_up_global_scales: self.shared.as_ref().and_then(|s| s.up.global_scales.as_ref()),
                    shared_down_weights: self.shared.as_ref().map(|s| &s.down.weights),
                    shared_down_scales: self.shared.as_ref().map(|s| &s.down.scales),
                    shared_down_zero_points: self.shared.as_ref().and_then(|s| s.down.zero_points.as_ref()),
                    shared_down_global_scales: self.shared.as_ref().and_then(|s| s.down.global_scales.as_ref()),
                    up_input_signs: self.up_input_signs.as_ref(),
                    up_output_signs: self.up_output_signs.as_ref(),
                    down_input_signs: self.down_input_signs.as_ref(),
                    down_output_signs: self.down_output_signs.as_ref(),
                },
                &mut output,
                batch_dim,
                tree_set.zip(stats.as_mut()).map(|(tree_set, stats)| MoeTreeSet {
                    node_weights: tree_set.node_weights,
                    stats: &mut **stats,
                    parameters: tree_set.parameters,
                }),
                command_buffer,
            )
            .map_err(MlpEncodeError::Backend)?;

        Ok(output)
    }
}
