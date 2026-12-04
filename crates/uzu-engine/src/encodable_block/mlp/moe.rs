use std::sync::Arc;

use thiserror::Error;

use crate::{
    backends::{
        Backend,
        common::{
            CommandBuffer, CommandBufferEncoding, Context, CpuBuffer, GlobalBufferCpuGpu, Kernels,
            gpu_types::{
                activation_type::ActivationType,
                hadamard_order::HADAMARD_TRANSFORM_BLOCK_SIZE,
                moe::{MoeRoutingMode, MoeWeights},
            },
            kernel::moe::{MoeExpertActivation, MoeKernel},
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
            hybrid_spec::{AnyIncoherenceProcessorSpec, HadamardSpec, HybridSpec, IncoherenceProcessingMode},
            int_spec::IntSpec,
        },
    },
    data_type::DataType,
    encodable_block::{
        linear::InputRhtParameters,
        mlp::{Mlp, MlpEncodeError},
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

fn is_u4_h32_spec(
    spec: &AnyWeightMatrixSpec,
    mode: IncoherenceProcessingMode,
) -> bool {
    matches!(
        spec,
        AnyWeightMatrixSpec::HybridSpec(HybridSpec {
            quantization_spec,
            incoherence_spec: Some(AnyIncoherenceProcessorSpec::HadamardSpec(HadamardSpec {
                block_size: HADAMARD_TRANSFORM_BLOCK_SIZE,
                processing_mode,
                ..
            })),
            ..
        }) if *processing_mode == mode && matches!(
            **quantization_spec,
            AnyWeightMatrixSpec::IntSpec(IntSpec {
                bits: 4,
                group_size: 64,
                is_symmetric: false,
                layout: Layout::OutputInput,
                ..
            })
        )
    )
}

fn upload_i32_slice<B: Backend>(
    context: &B::Context,
    values: &[i32],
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

struct GateBuffers<B: Backend> {
    weights: B::GlobalGpuBuffer,
    scales: Option<B::GlobalGpuBuffer>,
    zero_points: Option<B::GlobalGpuBuffer>,
    input_signs: Option<Arc<B::GlobalGpuBuffer>>,
}

struct ExpertBuffers<B: Backend> {
    up_weights: B::GlobalGpuBuffer,
    up_scales: B::GlobalGpuBuffer,
    up_zero_points: B::GlobalGpuBuffer,
    down_weights: B::GlobalGpuBuffer,
    down_scales: B::GlobalGpuBuffer,
    down_zero_points: B::GlobalGpuBuffer,
}

struct CommonExpertSigns {
    up_output: Option<Box<[i32]>>,
    down_input: Option<Box<[i32]>>,
    down_output: Option<Box<[i32]>>,
}

async fn load_experts<B: Backend>(
    tree: &ParameterTree<'_, B>,
    num_experts: u32,
    model_dimension: u32,
    hidden_dimension: u32,
    common_signs: &mut CommonExpertSigns,
    name: &str,
) -> Result<ExpertBuffers<B>, MoeMlpNewError<B>> {
    let up_output_dim = 2 * hidden_dimension;
    let up_weights_tree = tree.subtree("up_projection").subtree("weights");
    let up_spec = up_weights_tree.metadata::<AnyWeightMatrixSpec>("spec")?;
    if !is_u4_h32_spec(&up_spec, IncoherenceProcessingMode::InputOutput) {
        return Err(WeightMatrixError::UnsupportedConfiguration(format!("{name}.up_projection: {up_spec:?}")).into());
    }
    up_weights_tree.ignore("incoherence_signs.input_signs", &[model_dimension], DataType::I32)?;

    let up_groups = model_dimension.div_ceil(64);
    let padded_up_output_dim = up_output_dim.div_ceil(4) * 4;
    let up_q = up_weights_tree.subtree("quantized");
    let up_weights =
        up_q.read_buffer("weights", &[num_experts, up_output_dim, model_dimension / 2], DataType::U8).await?;
    let up_scales = up_q.read_buffer("scales", &[num_experts, up_groups, padded_up_output_dim], DataType::BF16).await?;
    let up_zero_points =
        up_q.read_buffer("zero_points", &[num_experts, up_groups, padded_up_output_dim / 2], DataType::U8).await?;
    let up_output_signs =
        up_weights_tree.read_slice::<i32>("incoherence_signs.output_signs", &[num_experts, up_output_dim]).await?;
    check_common_rows::<B>(
        &up_output_signs,
        up_output_dim as usize,
        &mut common_signs.up_output,
        &format!("{name}.up_projection output_signs"),
    )?;

    let down_weights_tree = tree.subtree("down_projection").subtree("weights");
    let down_spec = down_weights_tree.metadata::<AnyWeightMatrixSpec>("spec")?;
    if !is_u4_h32_spec(&down_spec, IncoherenceProcessingMode::InputOutput) {
        return Err(
            WeightMatrixError::UnsupportedConfiguration(format!("{name}.down_projection: {down_spec:?}")).into()
        );
    }

    let down_groups = hidden_dimension.div_ceil(64);
    let padded_down_output_dim = model_dimension.div_ceil(4) * 4;
    let down_q = down_weights_tree.subtree("quantized");
    let down_weights =
        down_q.read_buffer("weights", &[num_experts, model_dimension, hidden_dimension / 2], DataType::U8).await?;
    let down_scales =
        down_q.read_buffer("scales", &[num_experts, down_groups, padded_down_output_dim], DataType::BF16).await?;
    let down_zero_points = down_q
        .read_buffer("zero_points", &[num_experts, down_groups, padded_down_output_dim / 2], DataType::U8)
        .await?;

    let down_input_signs =
        down_weights_tree.read_slice::<i32>("incoherence_signs.input_signs", &[hidden_dimension]).await?;
    check_common_rows::<B>(
        &down_input_signs,
        hidden_dimension as usize,
        &mut common_signs.down_input,
        &format!("{name}.down_projection input_signs"),
    )?;

    let down_output_signs =
        down_weights_tree.read_slice::<i32>("incoherence_signs.output_signs", &[num_experts, model_dimension]).await?;
    check_common_rows::<B>(
        &down_output_signs,
        model_dimension as usize,
        &mut common_signs.down_output,
        &format!("{name}.down_projection output_signs"),
    )?;

    Ok(ExpertBuffers {
        up_weights,
        up_scales,
        up_zero_points,
        down_weights,
        down_scales,
        down_zero_points,
    })
}

pub struct MoeMlp<B: Backend> {
    model_dim: u32,
    kernel: <B::Kernels as Kernels>::MoeKernel,
    router_weights: B::GlobalGpuBuffer,
    router_bias: Option<B::GlobalGpuBuffer>,
    expert_bias: Option<B::GlobalGpuBuffer>,
    gate: Option<GateBuffers<B>>,
    routed: ExpertBuffers<B>,
    shared: Option<ExpertBuffers<B>>,
    up_output_signs: B::GlobalGpuBuffer,
    down_input_signs: B::GlobalGpuBuffer,
    down_output_signs: B::GlobalGpuBuffer,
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

        // Router: rotated BF16 (HybridSpec(FullPrecisionSpec OutputInput, HadamardSpec 32 Input)).
        let router_tree = parameter_tree.subtree("router");
        let router_weights_tree = router_tree.subtree("weights");
        let router_spec = router_weights_tree.metadata::<AnyWeightMatrixSpec>("spec")?;
        let router_supported = matches!(
            &router_spec,
            AnyWeightMatrixSpec::HybridSpec(HybridSpec {
                quantization_spec,
                incoherence_spec: Some(AnyIncoherenceProcessorSpec::HadamardSpec(HadamardSpec {
                    block_size: HADAMARD_TRANSFORM_BLOCK_SIZE,
                    processing_mode: IncoherenceProcessingMode::Input,
                    ..
                })),
                ..
            }) if matches!(
                **quantization_spec,
                AnyWeightMatrixSpec::FullPrecisionSpec(FullPrecisionSpec {
                    layout: Layout::OutputInput,
                    ..
                })
            )
        );
        if !router_supported {
            return Err(WeightMatrixError::UnsupportedConfiguration(format!("{router_spec:?}")).into());
        }

        let mut router_weights = router_weights_tree
            .subtree("quantized")
            .read_buffer("weights", &[num_routed, model_dimension], DataType::BF16)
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

        let router_input_signs =
            router_weights_tree.read_slice::<i32>("incoherence_signs.input_signs", &[model_dimension]).await?;
        let input_hadamard_factors = Arc::new(upload_i32_slice::<B>(context, &router_input_signs)?);

        // Optional shared-expert gate: unrotated BF16, or M-quant rotated (IntSpec 4-bit asymmetric group_size=64 +
        // Hadamard-32 input).
        let gate_weights_tree = parameter_tree.subtree("gate").subtree("weights");
        let gate_spec =
            has_shared_gate.then(|| gate_weights_tree.metadata::<AnyWeightMatrixSpec>("spec")).transpose()?;
        let gate = if let Some(AnyWeightMatrixSpec::FullPrecisionSpec(_)) = gate_spec {
            Some(GateBuffers {
                weights: gate_weights_tree.read_buffer("weights", &[1, model_dimension], DataType::BF16).await?,
                scales: None,
                zero_points: None,
                input_signs: Some(input_hadamard_factors.clone()),
            })
        } else if let Some(gate_spec) = gate_spec {
            if !is_u4_h32_spec(&gate_spec, IncoherenceProcessingMode::Input) {
                return Err(WeightMatrixError::UnsupportedConfiguration(format!("gate: {gate_spec:?}")).into());
            }
            let gate_input_signs =
                gate_weights_tree.read_slice::<i32>("incoherence_signs.input_signs", &[model_dimension]).await?;
            if gate_input_signs != router_input_signs {
                return Err(WeightMatrixError::UnsupportedConfiguration(
                    "gate input_signs must match router input_signs".to_string(),
                )
                .into());
            }
            let gate_groups = model_dimension.div_ceil(64);
            let gate_q = gate_weights_tree.subtree("quantized");
            Some(GateBuffers {
                weights: gate_q.read_buffer("weights", &[1, model_dimension / 2], DataType::U8).await?,
                scales: Some(gate_q.read_buffer("scales", &[gate_groups, 4], DataType::BF16).await?),
                zero_points: Some(gate_q.read_buffer("zero_points", &[gate_groups, 2], DataType::U8).await?),
                input_signs: None,
            })
        } else {
            None
        };

        let mut common_signs = CommonExpertSigns {
            up_output: None,
            down_input: None,
            down_output: None,
        };
        let mut routed = load_experts(
            &parameter_tree.subtree("routed_experts"),
            num_routed,
            model_dimension,
            hidden_dimension,
            &mut common_signs,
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
                    "shared_experts",
                )
                .await?,
            )
        } else {
            None
        };

        let up_output_signs = upload_i32_slice::<B>(context, common_signs.up_output.as_deref().unwrap())?;
        let down_input_signs = upload_i32_slice::<B>(context, common_signs.down_input.as_deref().unwrap())?;
        let down_output_signs = upload_i32_slice::<B>(context, common_signs.down_output.as_deref().unwrap())?;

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
        )
        .map_err(MoeMlpNewError::Backend)?;

        let (shared_up, shared_down) = match shared.as_mut() {
            Some(s) => (Some(&mut s.up_weights), Some(&mut s.down_weights)),
            None => (None, None),
        };
        kernel
            .prepare_weights(
                &mut router_weights,
                &mut routed.up_weights,
                &mut routed.down_weights,
                shared_up,
                shared_down,
                context,
            )
            .await
            .map_err(MoeMlpNewError::Backend)?;

        Ok((
            Self {
                model_dim: model_dimension,
                kernel,
                router_weights,
                router_bias,
                expert_bias,
                gate,
                routed,
                shared,
                up_output_signs,
                down_input_signs,
                down_output_signs,
            },
            Some(InputRhtParameters::h32(input_hadamard_factors)),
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
        let mut output = command_buffer
            .allocate_scratch_for_shape(&[batch_dim, self.model_dim], DataType::BF16)
            .map_err(MlpEncodeError::Backend)?;

        self.kernel
            .encode(
                &input,
                MoeWeights {
                    router_weights: &self.router_weights,
                    router_bias: self.router_bias.as_ref(),
                    expert_bias: self.expert_bias.as_ref(),
                    gate_weights: self.gate.as_ref().map(|g| &g.weights),
                    gate_scales: self.gate.as_ref().and_then(|g| g.scales.as_ref()),
                    gate_zero_points: self.gate.as_ref().and_then(|g| g.zero_points.as_ref()),
                    routed_up_weights: &self.routed.up_weights,
                    routed_up_scales: &self.routed.up_scales,
                    routed_up_zero_points: &self.routed.up_zero_points,
                    routed_down_weights: &self.routed.down_weights,
                    routed_down_scales: &self.routed.down_scales,
                    routed_down_zero_points: &self.routed.down_zero_points,
                    shared_up_weights: self.shared.as_ref().map(|s| &s.up_weights),
                    shared_up_scales: self.shared.as_ref().map(|s| &s.up_scales),
                    shared_up_zero_points: self.shared.as_ref().map(|s| &s.up_zero_points),
                    shared_down_weights: self.shared.as_ref().map(|s| &s.down_weights),
                    shared_down_scales: self.shared.as_ref().map(|s| &s.down_scales),
                    shared_down_zero_points: self.shared.as_ref().map(|s| &s.down_zero_points),
                    up_output_signs: &self.up_output_signs,
                    down_input_signs: &self.down_input_signs,
                    down_output_signs: &self.down_output_signs,
                    gate_input_signs: self.gate.as_ref().and_then(|g| g.input_signs.as_deref()),
                },
                &mut output,
                batch_dim,
                command_buffer,
            )
            .map_err(MlpEncodeError::Backend)?;

        Ok(output)
    }
}
