use thiserror::Error;

use super::{
    Mlp, MlpEncodeError,
    moe::{ExpertProjection, MoeMlpNewError, check_common_rows, load_bf16_projection},
    plain::PlainMlp,
};
use crate::{
    backends::common::{
        Backend, BufferRef, CommandBufferEncoding, Kernels,
        gpu_types::moe::MoeWeights,
        kernel::{
            TensorAddScaleKernel,
            latent_moe::{LatentMoeKernel, LatentMoeShape},
            matmul::{
                MatmulA, MatmulArguments, MatmulB, MatmulDOps, MatmulGather, MatmulKernel, MatmulOutput,
                TailBitingEncoding,
            },
            moe::MoeProjectionConfig,
        },
    },
    config::mlp::{
        latent_mixture_of_experts::LatentMixtureOfExpertsConfig,
        routing_function::{AnyRoutingFunction, sigmoid_routing::RoutingBias},
    },
    data_type::DataType,
    encodable_block::{
        linear::{
            InputAccess, InputPreparationMode, Linear, LinearBlockError, LinearEncodeError, LinearMatmulError,
            OutputBasis, OutputRows, OutputStack,
        },
        normalization::{Normalization, NormalizationNewError, ShortcutMode},
        residual::{ResidualNewError, ResidualStream, WideResidualRead},
        signs::sign_buffer,
    },
    safetensors::{ParameterLoaderError, ParameterTree},
};

const STREAM_COUNT: u32 = 3;

#[derive(Debug, Error)]
pub enum LatentMoeMlpNewError<B: Backend> {
    #[error("Backend error: {0}")]
    Backend(#[source] B::Error),
    #[error("Expert error: {0}")]
    Experts(#[from] MoeMlpNewError<B>),
    #[error("Parameter loader error: {0}")]
    ParameterLoader(#[from] ParameterLoaderError<B>),
    #[error("Linear error: {0}")]
    Linear(#[from] LinearBlockError<B>),
    #[error("Normalization error: {0}")]
    Normalization(#[from] NormalizationNewError<B>),
    #[error("Residual error: {0}")]
    Residual(#[from] Box<ResidualNewError<B>>),
    #[error("The experts must be tail-biting trellis coded")]
    ExpertFormat,
}

/// `shared(input) + up(norm(experts(down(shortcut))))`, routed on the shortcut.
pub struct LatentMoeMlp<B: Backend> {
    model_dim: u32,
    shared: PlainMlp<B>,
    shortcut_read: WideResidualRead<B>,
    shortcut_norm: Normalization<B>,
    down: OutputStack<B>,
    latent_dim: u32,
    experts: <B::Kernels as Kernels<B>>::LatentMoeKernel,
    num_experts: u32,
    router_kernel: <B::Kernels as Kernels<B>>::MatmulKernel,
    router: B::GlobalGpuBuffer,
    expert_bias: B::GlobalGpuBuffer,
    expert_up: ExpertProjection<B>,
    expert_down: ExpertProjection<B>,
    up_input_signs: B::GlobalGpuBuffer,
    up_output_signs: B::GlobalGpuBuffer,
    down_input_signs: B::GlobalGpuBuffer,
    down_output_signs: B::GlobalGpuBuffer,
    norm: Normalization<B>,
    up: Box<dyn Linear<B>>,
    add: <B::Kernels as Kernels<B>>::TensorAddScaleKernel,
}

impl<B: Backend> LatentMoeMlp<B> {
    pub async fn new(
        model_dim: u32,
        data_type: DataType,
        config: &LatentMixtureOfExpertsConfig,
        parameter_tree: &ParameterTree<'_, B>,
        context: &B::Context,
    ) -> Result<Self, LatentMoeMlpNewError<B>> {
        type ExpertKernel<B> = <<B as Backend>::Kernels as Kernels<B>>::LatentMoeKernel;
        let (experts, latent_dim, hidden_dim) =
            (config.num_routed_experts, config.latent_dim, config.expert_hidden_dim);
        assert_eq!(hidden_dim, ExpertKernel::<B>::HIDDEN_DIM);
        let AnyRoutingFunction::SigmoidRouting(routing) = &config.routing_function else {
            unimplemented!("latent experts are sigmoid-routed")
        };
        assert!(matches!(routing.bias_mode, Some(RoutingBias::Gating)));

        let up_tree = parameter_tree.subtree("routed_experts").subtree("up_projection").subtree("weights");
        let down_tree = parameter_tree.subtree("routed_experts").subtree("down_projection").subtree("weights");
        let (expert_up, up_configs) =
            ExpertProjection::load(&up_tree, experts, hidden_dim, latent_dim, "routed_experts.up_projection").await?;
        let (expert_down, down_configs) =
            ExpertProjection::load(&down_tree, experts, latent_dim, hidden_dim, "routed_experts.down_projection")
                .await?;
        let encodings = |configs: &[MoeProjectionConfig]| -> Result<Vec<TailBitingEncoding>, LatentMoeMlpNewError<B>> {
            configs
                .iter()
                .map(|config| match config {
                    MoeProjectionConfig::MiraiS(encoding) => Ok(*encoding),
                    _ => Err(LatentMoeMlpNewError::ExpertFormat),
                })
                .collect()
        };
        let kernel = ExpertKernel::<B>::new(
            context,
            LatentMoeShape {
                model_dim,
                latent_dim,
                num_experts: experts,
                num_active_experts: config.num_active_routed_experts,
                weight_scale: routing.weight_scale,
                activation: config.activation.act_type(),
                activation_alpha: config.activation.alpha(),
            },
            &encodings(&up_configs)?,
            &encodings(&down_configs)?,
        )
        .map_err(LatentMoeMlpNewError::Backend)?;

        let upload = |words: &[u32]| sign_buffer::<B>(context, words).map_err(LatentMoeMlpNewError::Backend);
        let mut up_input = None;
        let rows = up_tree.read_slice::<u32>("incoherence_signs.input_signs", &[experts, latent_dim / 32]).await?;
        check_common_rows::<u32, B>(&rows, (latent_dim / 32) as usize, &mut up_input, "expert input signs")?;

        let router = load_bf16_projection(
            "router",
            parameter_tree.subtree("router").subtree("weights"),
            [experts, model_dim],
            None,
        )
        .await?;
        let shortcut_tree = parameter_tree.subtree("shortcut");
        let latent_down_tree = parameter_tree.subtree("latent_down_projection").subtree("weights");
        let norm = |dim, config, tree| {
            Normalization::new(dim, data_type, data_type, None, ShortcutMode::None, config, tree, context)
        };
        Ok(Self {
            model_dim,
            shared: PlainMlp::new(
                model_dim,
                config.shared_hidden_dim,
                data_type,
                &config.activation,
                &parameter_tree.subtree("shared_expert"),
                context,
            )
            .await?,
            shortcut_read: WideResidualRead::new(model_dim, STREAM_COUNT, true, &shortcut_tree, context)
                .await
                .map_err(Box::new)?,
            shortcut_norm: norm(model_dim, &config.shortcut_norm_config, &shortcut_tree.subtree("norm")).await?,
            down: OutputStack::load(
                model_dim,
                latent_dim,
                data_type,
                data_type,
                data_type,
                latent_down_tree.metadata("spec").map_err(LinearBlockError::from)?,
                &latent_down_tree,
                None,
                InputPreparationMode::InLinear,
                InputAccess::Preserve,
                OutputBasis::Original,
                context,
            )
            .await?
            .0,
            latent_dim,
            num_experts: experts,
            router_kernel: <B::Kernels as Kernels<B>>::MatmulKernel::new(
                context,
                DataType::BF16,
                DataType::BF16,
                DataType::F32,
            )
            .map_err(|error| LinearBlockError::from(LinearMatmulError::Matmul(error)))?,
            router,
            experts: kernel,
            expert_bias: parameter_tree.read_buffer("expert_bias", &[experts], DataType::F32).await?,
            expert_up,
            expert_down,
            up_input_signs: upload(&up_input.unwrap())?,
            up_output_signs: upload(
                &up_tree.read_slice::<u32>("incoherence_signs.output_signs", &[experts, hidden_dim / 32]).await?,
            )?,
            down_input_signs: upload(
                &down_tree.read_slice::<u32>("incoherence_signs.input_signs", &[experts, hidden_dim / 32]).await?,
            )?,
            down_output_signs: upload(
                &down_tree.read_slice::<u32>("incoherence_signs.output_signs", &[experts, latent_dim / 32]).await?,
            )?,
            norm: norm(latent_dim, &config.latent_norm_config, &parameter_tree.subtree("latent_norm")).await?,
            up: <dyn Linear<B>>::new(
                latent_dim,
                model_dim,
                data_type,
                false,
                &parameter_tree.subtree("latent_up_projection"),
                context,
            )
            .await?,
            add: <B::Kernels as Kernels<B>>::TensorAddScaleKernel::new(context, data_type, true, true)
                .map_err(LatentMoeMlpNewError::Backend)?,
        })
    }

    fn weights(&self) -> MoeWeights<'_, B> {
        MoeWeights {
            router_weights: &self.router,
            router_bias: None,
            expert_bias: Some(&self.expert_bias),
            gate_weights: None,
            routed_up_weights: &self.expert_up.weights,
            routed_up_scales: &self.expert_up.scales,
            routed_up_zero_points: None,
            routed_up_global_scales: None,
            routed_down_weights: &self.expert_down.weights,
            routed_down_scales: &self.expert_down.scales,
            routed_down_zero_points: None,
            routed_down_global_scales: None,
            shared_up_weights: None,
            shared_up_scales: None,
            shared_up_zero_points: None,
            shared_up_global_scales: None,
            shared_down_weights: None,
            shared_down_scales: None,
            shared_down_zero_points: None,
            shared_down_global_scales: None,
            up_input_signs: Some(&self.up_input_signs),
            up_output_signs: Some(&self.up_output_signs),
            down_input_signs: Some(&self.down_input_signs),
            down_output_signs: Some(&self.down_output_signs),
        }
    }
}

impl<B: Backend> Mlp<B> for LatentMoeMlp<B> {
    fn encode_shortcut(
        &self,
        stream: &mut ResidualStream<B>,
        batch_dim: u32,
        command_buffer: &mut B::Encoder,
    ) -> Result<Option<B::ScratchBuffer>, MlpEncodeError<B>> {
        self.shortcut_read
            .encode_before_pending(stream, &self.shortcut_norm, batch_dim, command_buffer)
            .map(Some)
            .map_err(MlpEncodeError::Backend)
    }

    fn encode(
        &self,
        input: B::ScratchBuffer,
        shortcut: Option<B::ScratchBuffer>,
        batch_dim: u32,
        command_buffer: &mut B::Encoder,
    ) -> Result<B::ScratchBuffer, MlpEncodeError<B>> {
        let shortcut = shortcut.expect("latent experts read the shortcut");
        let command_buffer = &mut *command_buffer.debug_group("mlp (latent moe)");
        let mut output = self.shared.encode(input, None, batch_dim, command_buffer)?;

        let latent = self.down.encode_input(
            MatmulA::full_precision(shortcut.subrange(..)),
            batch_dim,
            OutputRows::<&B::ScratchBuffer>::Prefix(self.latent_dim),
            command_buffer,
        )?;
        let mut logits = command_buffer
            .allocate_scratch_for_shape(&[batch_dim, self.num_experts], DataType::F32)
            .map_err(MlpEncodeError::Backend)?;
        self.router_kernel
            .encode(
                MatmulArguments {
                    a: MatmulA::full_precision(shortcut.subrange(..)),
                    b: MatmulB::full_precision(self.router.subrange(..)),
                    b_leading_dimension: None,
                    b_transpose: true,
                    output: MatmulOutput {
                        values: &mut logits,
                        row_stride: None,
                        ops: MatmulDOps::none(),
                    },
                    gather: None::<MatmulGather<&B::ScratchBuffer>>,
                    m: batch_dim,
                    n: self.num_experts,
                    k: self.model_dim,
                },
                command_buffer,
            )
            .map_err(LinearEncodeError::Matmul)?;
        let routed = self
            .experts
            .encode(&mut logits, &latent, self.weights(), batch_dim, command_buffer)
            .map_err(MlpEncodeError::Backend)?;
        let routed = self
            .norm
            .encode(&routed, 0, batch_dim, None::<&mut B::ScratchBuffer>, command_buffer)
            .map_err(MlpEncodeError::Backend)?;
        let routed = self.up.encode(routed, batch_dim, command_buffer)?;
        let elements = batch_dim * self.model_dim;
        self.add.encode(None::<&B::ScratchBuffer>, Some(&routed), &mut output, elements, elements, 1.0, command_buffer);
        Ok(output)
    }
}
