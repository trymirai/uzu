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
            CommandBuffer, CommandBufferEncoding, Context, CpuBuffer, GlobalBufferCpuGpu, Kernels,
            gpu_types::{
                activation_type::ActivationType,
                hadamard_order::HADAMARD_TRANSFORM_BLOCK_SIZE,
                moe::{MoeExpertFormat, MoeRoutingMode, MoeWeights},
                trellis::TrellisCodebook,
            },
            kernel::{
                matmul::TrellisFormat,
                moe::{MoeExpertActivation, MoeKernel, MoeTreeSet},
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
                AnyIncoherenceProcessorSpec, HadamardSpec, HybridSpec, IncoherenceProcessingMode, KroneckerSpec,
            },
            int_spec::IntSpec,
            microfloat_spec::{MicrofloatScaleMode, MicrofloatSpec},
            qtip_gaussian::QtipGaussianExpertsSpec,
        },
    },
    data_type::DataType,
    encodable_block::{
        linear::InputRhtParameters,
        mlp::{Mlp, MlpEncodeError, MlpTreeSet},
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

fn trellis_experts_spec(spec: &AnyWeightMatrixSpec) -> Option<&QtipGaussianExpertsSpec> {
    match spec {
        AnyWeightMatrixSpec::HybridSpec(HybridSpec {
            quantization_spec,
            incoherence_spec:
                Some(AnyIncoherenceProcessorSpec::KroneckerSpec(KroneckerSpec {
                    processing_mode: IncoherenceProcessingMode::Input,
                    ..
                })),
            ..
        }) => match &**quantization_spec {
            AnyWeightMatrixSpec::QtipGaussianExpertsSpec(experts) => Some(experts),
            _ => None,
        },
        _ => None,
    }
}

fn upload_i32_slice<B: Backend>(
    context: &B::Context,
    values: &[i32],
) -> Result<B::GlobalGpuBuffer, MoeMlpNewError<B>> {
    let mut staging = context.create_buffer_cpu_gpu(size_of_val(values)).map_err(MoeMlpNewError::Backend)?;
    staging.copyin(values);
    staging.handoff().map_err(MoeMlpNewError::Backend)
}

fn upload_u32_slice<B: Backend>(
    context: &B::Context,
    values: &[u32],
) -> Result<B::GlobalGpuBuffer, MoeMlpNewError<B>> {
    let mut staging = context.create_buffer_cpu_gpu(size_of_val(values)).map_err(MoeMlpNewError::Backend)?;
    staging.copyin(values);
    staging.handoff().map_err(MoeMlpNewError::Backend)
}

fn check_common_rows<B: Backend>(
    rows: &[i32],
    row_len: usize,
    expected: &mut Option<Box<[i32]>>,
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
        format: MoeExpertFormat,
        experts: u32,
        rows: u32,
        cols: u32,
    ) -> Result<Self, MoeMlpNewError<B>> {
        let (weights, scales, zero_points, global_scales) = match format {
            MoeExpertFormat::MiraiM => {
                let q = tree.subtree("quantized");
                let groups = cols.div_ceil(64);
                let padded = rows.next_multiple_of(4);
                (
                    q.read_buffer("weights", &[experts, rows, cols / 2], DataType::U8).await?,
                    q.read_buffer("scales", &[experts, groups, padded], DataType::BF16).await?,
                    Some(q.read_buffer("zero_points", &[experts, groups, padded / 2], DataType::U8).await?),
                    None,
                )
            },
            MoeExpertFormat::MiraiS => unreachable!("trellis experts load through load_trellis_projection"),
            MoeExpertFormat::Nvfp4 => (
                tree.read_buffer("weights", &[experts, rows, cols / 2], DataType::U8).await?,
                tree.read_buffer("scales", &[experts, rows, cols / 16], DataType::F8E4M3).await?,
                None,
                Some(tree.read_buffer("global_scale", &[experts], DataType::F32).await?),
            ),
        };
        Ok(Self {
            weights,
            scales,
            zero_points,
            global_scales,
        })
    }
}

/// Trellis experts fill the weights with concatenated codes, scales with f32 row scales [E, rows],
/// and zero_points with each expert's `(byte_offset, transition_bits)` pair.
async fn load_trellis_projection<B: Backend>(
    tree: &ParameterTree<'_, B>,
    num_experts: u32,
    rows: u32,
    cols: u32,
    common_signs: &mut Option<Box<[i32]>>,
    common_codebook: &mut Option<TrellisCodebook>,
    context: &B::Context,
    name: &str,
) -> Result<ExpertProjection<B>, MoeMlpNewError<B>> {
    let unsupported = |what: String| -> MoeMlpNewError<B> { WeightMatrixError::UnsupportedConfiguration(what).into() };
    let spec = tree.metadata::<AnyWeightMatrixSpec>("spec")?;
    let Some(QtipGaussianExpertsSpec {
        vector_width: 2,
        transition_bits,
        restart_columns: 0,
        codebook,
        layout: Layout::OutputInput,
        ..
    }) = trellis_experts_spec(&spec)
    else {
        return Err(unsupported(format!("{name}: {spec:?}")));
    };
    if transition_bits.len() != num_experts as usize || transition_bits.iter().any(|t| !(3..=10).contains(t)) {
        return Err(unsupported(format!("{name}: transition bits {transition_bits:?}")));
    }
    if *tree.read_slice::<f32>("incoherence_signs.orthogonal_factor", &[1, 1]).await? != [1.0] {
        return Err(unsupported(format!("{name}: orthogonal factor")));
    }
    let signs = tree.read_slice::<i32>("incoherence_signs.signs", &[cols]).await?;
    check_common_rows::<B>(&signs, cols as usize, common_signs, &format!("{name} Kronecker signs"))?;
    if common_codebook.get_or_insert(*codebook) != codebook {
        return Err(unsupported(format!("{name}: codebook must be identical across experts")));
    }

    let mut experts = Vec::with_capacity(2 * transition_bits.len());
    let mut offset = 0u32;
    for &transition_bits in transition_bits {
        experts.extend([offset, transition_bits]);
        let format = TrellisFormat {
            vector_width: 2,
            transition_bits,
            restart_columns: None,
        };
        offset = rows
            .checked_mul(format.code_row_bytes(cols))
            .and_then(|bytes| offset.checked_add(bytes))
            .ok_or_else(|| unsupported(format!("{name}: codes exceed 4 GiB")))?;
    }
    let mut staging =
        context.create_buffer_cpu_gpu(size_of_val(experts.as_slice())).map_err(MoeMlpNewError::Backend)?;
    staging.copyin(experts.as_slice());
    let quantized = tree.subtree("quantized");
    Ok(ExpertProjection {
        weights: quantized.read_buffer("codes", &[offset], DataType::U8).await?,
        scales: quantized.read_buffer("scales", &[num_experts, rows], DataType::F32).await?,
        zero_points: Some(staging.handoff().map_err(MoeMlpNewError::Backend)?),
        global_scales: None,
    })
}

struct ExpertBuffers<B: Backend> {
    format: MoeExpertFormat,
    up: ExpertProjection<B>,
    down: ExpertProjection<B>,
}

struct CommonExpertSigns {
    up_input: Option<Box<[i32]>>,
    up_output: Option<Box<[i32]>>,
    down_input: Option<Box<[i32]>>,
    down_output: Option<Box<[i32]>>,
    trellis_input: Option<Box<[i32]>>,
    codebooks: [Option<TrellisCodebook>; 2],
}

async fn load_experts<B: Backend>(
    tree: &ParameterTree<'_, B>,
    num_experts: u32,
    model_dimension: u32,
    hidden_dimension: u32,
    common_signs: &mut CommonExpertSigns,
    context: &B::Context,
    name: &str,
) -> Result<ExpertBuffers<B>, MoeMlpNewError<B>> {
    let up = tree.subtree("up_projection").subtree("weights");
    let down = tree.subtree("down_projection").subtree("weights");
    if trellis_experts_spec(&up.metadata::<AnyWeightMatrixSpec>("spec")?).is_some() {
        let [up_codebook, down_codebook] = &mut common_signs.codebooks;
        return Ok(ExpertBuffers {
            format: MoeExpertFormat::MiraiS,
            up: load_trellis_projection(
                &up,
                num_experts,
                2 * hidden_dimension,
                model_dimension,
                &mut common_signs.trellis_input,
                up_codebook,
                context,
                &format!("{name}.up_projection"),
            )
            .await?,
            down: load_trellis_projection(
                &down,
                num_experts,
                model_dimension,
                hidden_dimension,
                &mut common_signs.down_input,
                down_codebook,
                context,
                &format!("{name}.down_projection"),
            )
            .await?,
        });
    }
    let format = |weights: &ParameterTree<'_, B>, projection| -> Result<_, MoeMlpNewError<B>> {
        let spec = weights.metadata::<AnyWeightMatrixSpec>("spec")?;
        if h32_quantization(&spec, IncoherenceProcessingMode::InputOutput).is_some_and(is_u4_spec) {
            Ok(MoeExpertFormat::MiraiM)
        } else if matches!(
            spec,
            AnyWeightMatrixSpec::MicrofloatSpec(MicrofloatSpec {
                bits: 4,
                group_size: 16,
                scale_mode: MicrofloatScaleMode::Nvfp4,
                layout: Layout::OutputInput,
                ..
            })
        ) {
            Ok(MoeExpertFormat::Nvfp4)
        } else {
            Err(WeightMatrixError::UnsupportedConfiguration(format!("{name}.{projection}: {spec:?}")).into())
        }
    };
    let expert_format = format(&up, "up_projection")?;
    if expert_format != format(&down, "down_projection")? {
        return Err(WeightMatrixError::UnsupportedConfiguration(format!("{name} up and down formats differ")).into());
    }
    let up_dim = 2 * hidden_dimension;
    if expert_format == MoeExpertFormat::MiraiM {
        for (weights, field, shape, target) in [
            (&up, "incoherence_signs.input_signs", vec![model_dimension], &mut common_signs.up_input),
            (&up, "incoherence_signs.output_signs", vec![num_experts, up_dim], &mut common_signs.up_output),
            (&down, "incoherence_signs.input_signs", vec![hidden_dimension], &mut common_signs.down_input),
            (
                &down,
                "incoherence_signs.output_signs",
                vec![num_experts, model_dimension],
                &mut common_signs.down_output,
            ),
        ] {
            let rows = weights.read_slice::<i32>(field, &shape).await?;
            check_common_rows::<B>(&rows, *shape.last().unwrap() as usize, target, &format!("{name}.{field}"))?;
        }
    }
    Ok(ExpertBuffers {
        format: expert_format,
        up: ExpertProjection::load(&up, expert_format, num_experts, up_dim, model_dimension).await?,
        down: ExpertProjection::load(&down, expert_format, num_experts, model_dimension, hidden_dimension).await?,
    })
}

pub struct MoeMlp<B: Backend> {
    model_dim: u32,
    kernel: <B::Kernels as Kernels>::MoeKernel,
    router_weights: B::GlobalGpuBuffer,
    router_bias: Option<B::GlobalGpuBuffer>,
    expert_bias: Option<B::GlobalGpuBuffer>,
    gate_weights: Option<B::GlobalGpuBuffer>,
    routed: ExpertBuffers<B>,
    shared: Option<ExpertBuffers<B>>,
    up_output_signs: Option<B::GlobalGpuBuffer>,
    down_input_signs: Option<B::GlobalGpuBuffer>,
    down_output_signs: Option<B::GlobalGpuBuffer>,
    input_signs: Option<B::GlobalGpuBuffer>,
    codebooks: Option<B::GlobalGpuBuffer>,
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
            trellis_input: None,
            codebooks: [None, None],
        };
        let mut routed = load_experts(
            &parameter_tree.subtree("routed_experts"),
            num_routed,
            model_dimension,
            hidden_dimension,
            &mut common_signs,
            context,
            "routed_experts",
        )
        .await?;
        let mut shared = if num_shared > 0 {
            Some(
                load_experts(
                    &parameter_tree.subtree("shared_experts"),
                    num_shared,
                    model_dimension,
                    hidden_dimension,
                    &mut common_signs,
                    context,
                    "shared_experts",
                )
                .await?,
            )
        } else {
            None
        };

        if shared.as_ref().is_some_and(|s| s.format != routed.format) {
            return Err(
                WeightMatrixError::UnsupportedConfiguration("Routed and shared expert formats differ".into()).into()
            );
        }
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
            // With trellis experts, router and gate read the unrotated input.
            let signs = if routed.format == MoeExpertFormat::MiraiS {
                None
            } else {
                Some(input_signs.ok_or_else(|| {
                    WeightMatrixError::UnsupportedConfiguration(
                        "shared expert gate requires hybrid router and expert up projections".into(),
                    )
                })?)
            };
            Some(
                load_bf16_projection(
                    "shared expert gate",
                    parameter_tree.subtree("gate").subtree("weights"),
                    [1, model_dimension],
                    signs,
                )
                .await?,
            )
        } else {
            None
        };
        let fused_input_rht = input_signs
            .map(|signs| upload_i32_slice::<B>(context, signs).map(|buffer| InputRhtParameters::h32(Arc::new(buffer))))
            .transpose()?;
        let up_output_signs =
            common_signs.up_output.as_deref().map(|s| upload_i32_slice::<B>(context, s)).transpose()?;
        let down_input_signs =
            common_signs.down_input.as_deref().map(|s| upload_i32_slice::<B>(context, s)).transpose()?;
        let down_output_signs =
            common_signs.down_output.as_deref().map(|s| upload_i32_slice::<B>(context, s)).transpose()?;
        let trellis_input_signs =
            common_signs.trellis_input.as_deref().map(|s| upload_i32_slice::<B>(context, s)).transpose()?;
        let codebooks = match common_signs.codebooks {
            [Some(up), Some(down)] => {
                let mut staging =
                    context.create_buffer_cpu_gpu(2 * size_of::<TrellisCodebook>()).map_err(MoeMlpNewError::Backend)?;
                staging.copyin(bytemuck::cast_slice::<_, f32>(&[up, down]));
                Some(staging.handoff().map_err(MoeMlpNewError::Backend)?)
            },
            _ => None,
        };

        let kernel = <B::Kernels as Kernels>::MoeKernel::new(
            context,
            model_dimension,
            hidden_dimension,
            num_shared,
            num_routed,
            config.num_routed_active_experts,
            has_shared_gate,
            config.router_has_biases,
            routing_mode,
            weight_scale,
            activation,
            routed.format,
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
                up_output_signs,
                down_input_signs,
                down_output_signs,
                input_signs: trellis_input_signs,
                codebooks,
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
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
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
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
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
                    up_output_signs: self.up_output_signs.as_ref(),
                    down_input_signs: self.down_input_signs.as_ref(),
                    down_output_signs: self.down_output_signs.as_ref(),
                    input_signs: self.input_signs.as_ref(),
                    codebooks: self.codebooks.as_ref(),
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
