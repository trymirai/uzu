use crate::{
    backends::common::{
        Backend, Buffer, BufferMut, BufferRef, CommandBuffer, CommandBufferEncoding, CommandBufferExecutable,
        CommandBufferPending, Context, DeviceCapabilities, Kernels,
        gpu_types::{
            activation_type::ActivationType,
            confidence_head::{RELATIONS, SLOT_NUMBERS, TREE_ROWS_MAX},
        },
        kernel::{
            ActivationKernel, ConfidenceHeadTreeAttentionKernel, ConfidenceHeadTreeGemmKernel,
            ConfidenceHeadTreeInputKernel, ConfidenceHeadTreeNormGemmKernel, ConfidenceHeadTreeRelationsKernel,
        },
    },
    config::{
        confidence_head::ConfidenceHeadConfig,
        confidence_head_tree_attention::ConfidenceHeadTreeAttentionConfig,
        normalization::{NormalizationConfig, UpcastMode},
        weight_matrix::{AnyWeightMatrixSpec, Layout},
    },
    data_type::DataType,
    encodable_block::{
        confidence_head::{ConfidenceHeadError, DATA_TYPE},
        linear::Linear,
        normalization::{Normalization, ShortcutMode},
    },
    safetensors::ParameterTree,
};

struct TreeAttentionLayer<B: Backend> {
    attention_norm: Normalization<B>,
    qkv: Box<dyn Linear<B>>,
    out: Box<dyn Linear<B>>,
    mlp_norm: Normalization<B>,
    up: Box<dyn Linear<B>>,
    down: Box<dyn Linear<B>>,
}

/// The tree block's dense layers that follow a layer norm, with their raw parameters for the fused norm + dense
/// kernel: per layer the qkv and up projections, and both coupling projections stacked (node rows, then child rows).
struct FusedNorms<B: Backend> {
    qkv: Box<[(B::GlobalGpuBuffer, B::GlobalGpuBuffer)]>,
    up: Box<[(B::GlobalGpuBuffer, B::GlobalGpuBuffer)]>,
    /// The out and down projections for the tree GEMM kernel (one dispatch each, the down projection's split-K plan
    /// included), when their shapes allow it.
    projections: Option<Projections<B>>,
    couple: (B::GlobalGpuBuffer, B::GlobalGpuBuffer),
    shifts_width: u32,
    first: <B::Kernels as Kernels>::ConfidenceHeadTreeNormGemmKernel,
    attention: <B::Kernels as Kernels>::ConfidenceHeadTreeNormGemmKernel,
    mlp: <B::Kernels as Kernels>::ConfidenceHeadTreeNormGemmKernel,
    last: <B::Kernels as Kernels>::ConfidenceHeadTreeNormGemmKernel,
}

struct Projections<B: Backend> {
    out: Box<[(B::GlobalGpuBuffer, B::GlobalGpuBuffer)]>,
    down: Box<[(B::GlobalGpuBuffer, B::GlobalGpuBuffer)]>,
    out_kernel: <B::Kernels as Kernels>::ConfidenceHeadTreeGemmKernel,
    down_kernel: <B::Kernels as Kernels>::ConfidenceHeadTreeGemmKernel,
}

/// The fused kernel's width.
const FUSED_WIDTH: u32 = 256;
/// Inputs per K partition of the Gemm's split-K plans.
const PARTITION_INPUTS: u32 = 256;

pub struct TreeAttention<B: Backend> {
    config: ConfidenceHeadTreeAttentionConfig,
    fused: Option<FusedNorms<B>>,
    node_in: Box<dyn Linear<B>>,
    child_in: Box<dyn Linear<B>>,
    depth_embedding: B::GlobalGpuBuffer,
    relation_bias: B::GlobalGpuBuffer,
    layers: Box<[TreeAttentionLayer<B>]>,
    final_norm: Normalization<B>,
    couple_node: Box<dyn Linear<B>>,
    couple_child: Box<dyn Linear<B>>,
    activation: <B::Kernels as Kernels>::ActivationKernel,
    input: <B::Kernels as Kernels>::ConfidenceHeadTreeInputKernel,
    relations: <B::Kernels as Kernels>::ConfidenceHeadTreeRelationsKernel,
    attention: <B::Kernels as Kernels>::ConfidenceHeadTreeAttentionKernel,
}

impl<B: Backend> TreeAttention<B> {
    pub async fn new(
        head_config: &ConfidenceHeadConfig,
        config: &ConfidenceHeadTreeAttentionConfig,
        parameter_tree: &ParameterTree<'_, B>,
        context: &B::Context,
    ) -> Result<Self, ConfidenceHeadError<B>> {
        let width = config.model_dim;
        let norm_config = &head_config.norm_config;
        let mut layers = Vec::with_capacity(config.num_layers as usize);
        for index in 0..config.num_layers {
            let layer = parameter_tree.subtree("layers").subtree(&index.to_string());
            let first = if index == 0 {
                ShortcutMode::Copy
            } else {
                ShortcutMode::Add
            };
            let attention_norm = Normalization::new(
                width,
                DATA_TYPE,
                DATA_TYPE,
                None,
                first,
                norm_config,
                &layer.subtree("attention_norm"),
                context,
            )
            .await?;
            let qkv = <dyn Linear<B>>::new(width, 3 * width, DATA_TYPE, true, &layer.subtree("qkv"), context).await?;
            let out = <dyn Linear<B>>::new(width, width, DATA_TYPE, true, &layer.subtree("out"), context).await?;
            let mlp_norm = Normalization::new(
                width,
                DATA_TYPE,
                DATA_TYPE,
                None,
                ShortcutMode::Add,
                norm_config,
                &layer.subtree("mlp_norm"),
                context,
            )
            .await?;
            let up =
                <dyn Linear<B>>::new(width, config.hidden_dim, DATA_TYPE, true, &layer.subtree("up"), context).await?;
            let down = <dyn Linear<B>>::new(config.hidden_dim, width, DATA_TYPE, true, &layer.subtree("down"), context)
                .await?;
            layers.push(TreeAttentionLayer {
                attention_norm,
                qkv,
                out,
                mlp_norm,
                up,
                down,
            });
        }
        let final_mode = if layers.is_empty() {
            ShortcutMode::None
        } else {
            ShortcutMode::Add
        };
        let node_in = <dyn Linear<B>>::new(
            head_config.model_dim,
            width,
            DATA_TYPE,
            true,
            &parameter_tree.subtree("node_in"),
            context,
        )
        .await?;
        let child_in = <dyn Linear<B>>::new(
            head_config.model_dim + SLOT_NUMBERS,
            width,
            DATA_TYPE,
            true,
            &parameter_tree.subtree("child_in"),
            context,
        )
        .await?;
        let depth_embedding =
            parameter_tree.read_buffer("depth_embedding", &[head_config.max_depth + 1, width], DATA_TYPE).await?;
        let relation_bias =
            parameter_tree.read_buffer("relation_bias", &[config.num_heads, RELATIONS], DATA_TYPE).await?;
        let final_norm = Normalization::new(
            width,
            DATA_TYPE,
            DATA_TYPE,
            None,
            final_mode,
            norm_config,
            &parameter_tree.subtree("final_norm"),
            context,
        )
        .await?;
        let couple_node = <dyn Linear<B>>::new(
            width,
            head_config.model_dim,
            DATA_TYPE,
            true,
            &parameter_tree.subtree("couple_node"),
            context,
        )
        .await?;
        let couple_child = <dyn Linear<B>>::new(
            width,
            head_config.model_dim,
            DATA_TYPE,
            true,
            &parameter_tree.subtree("couple_child"),
            context,
        )
        .await?;
        let head_dim = width / config.num_heads;
        if !matches!(head_dim, 32 | 64) {
            return Err(ConfidenceHeadError::UnsupportedShape(format!("tree attention heads of width {head_dim}")));
        }
        let attention =
            <B::Kernels as Kernels>::ConfidenceHeadTreeAttentionKernel::new(context, config.num_heads, head_dim)
                .map_err(ConfidenceHeadError::Backend)?;
        let fused = FusedNorms::load(head_config, config, parameter_tree, context).await?;

        Ok(Self {
            config: config.clone(),
            fused,
            node_in,
            child_in,
            depth_embedding,
            relation_bias,
            layers: layers.into_boxed_slice(),
            final_norm,
            couple_node,
            couple_child,
            activation: <B::Kernels as Kernels>::ActivationKernel::new(context, DATA_TYPE, true)
                .map_err(ConfidenceHeadError::Backend)?,
            input: <B::Kernels as Kernels>::ConfidenceHeadTreeInputKernel::new(context)
                .map_err(ConfidenceHeadError::Backend)?,
            relations: <B::Kernels as Kernels>::ConfidenceHeadTreeRelationsKernel::new(context)
                .map_err(ConfidenceHeadError::Backend)?,
            attention,
        })
    }

    /// Leaves the fused kernels out, as on a device without a matrix unit.
    #[cfg(test)]
    pub fn use_separate_layers(&mut self) {
        self.fused = None;
    }

    pub fn encode(
        &self,
        node_inputs: B::ScratchBuffer,
        child_inputs: B::ScratchBuffer,
        frontier: impl BufferRef<Backend = B>,
        row_slots: &B::ScratchBuffer,
        slot_rows: &B::ScratchBuffer,
        slot_ancestors: impl BufferRef<Backend = B>,
        ancestor_stride: u32,
        slots: u32,
        rows: u32,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<(B::ScratchBuffer, B::ScratchBuffer), ConfidenceHeadError<B>> {
        if rows > TREE_ROWS_MAX {
            return Err(ConfidenceHeadError::UnsupportedShape(format!("tree attention over {rows} rows")));
        }
        let width = self.config.model_dim;
        let child_in = self.child_in.encode(child_inputs, rows - 1, command_buffer)?;
        let node_in = self.node_in.encode(node_inputs, slots, command_buffer)?;
        let mut hidden = command_buffer
            .allocate_scratch_for_shape(&[rows, width], DATA_TYPE)
            .map_err(ConfidenceHeadError::Backend)?;
        self.input.encode(
            &self.depth_embedding,
            &child_in,
            &node_in,
            frontier,
            row_slots,
            &mut hidden,
            rows,
            width,
            command_buffer,
        );

        let mut relations = command_buffer
            .allocate_scratch_for_shape(&[rows, rows], DataType::U32)
            .map_err(ConfidenceHeadError::Backend)?;
        self.relations.encode(
            frontier,
            slot_ancestors,
            slot_rows,
            &mut relations,
            rows,
            ancestor_stride,
            command_buffer,
        );
        if let Some(fused) = &self.fused {
            return self.encode_fused(fused, hidden, &relations, rows, command_buffer);
        }
        let mut residual = command_buffer
            .allocate_scratch_for_shape(&[rows, width], DATA_TYPE)
            .map_err(ConfidenceHeadError::Backend)?;
        for layer in &self.layers {
            let normalized = layer
                .attention_norm
                .encode(&hidden, 0, rows, Some(&mut residual), command_buffer)
                .map_err(ConfidenceHeadError::Backend)?;
            let qkv = layer.qkv.encode(normalized, rows, command_buffer)?;
            let mut attended = command_buffer
                .allocate_scratch_for_shape(&[rows, width], DATA_TYPE)
                .map_err(ConfidenceHeadError::Backend)?;
            self.encode_attention(&qkv, &relations, &mut attended, rows, command_buffer);
            let projected = layer.out.encode(attended, rows, command_buffer)?;
            let normalized = layer
                .mlp_norm
                .encode(&projected, 0, rows, Some(&mut residual), command_buffer)
                .map_err(ConfidenceHeadError::Backend)?;
            let mut raised = layer.up.encode(normalized, rows, command_buffer)?;
            self.activation.encode(
                None::<&B::ScratchBuffer>,
                &mut raised,
                rows * self.config.hidden_dim,
                ActivationType::SILU,
                1.0,
                command_buffer,
            );
            hidden = layer.down.encode(raised, rows, command_buffer)?;
        }
        let shortcut = (!self.layers.is_empty()).then_some(&mut residual);
        let finished =
            self.final_norm.encode(&hidden, 0, rows, shortcut, command_buffer).map_err(ConfidenceHeadError::Backend)?;
        let mut finished_copy =
            command_buffer.allocate_scratch(finished.size()).map_err(ConfidenceHeadError::Backend)?;
        command_buffer.encode_copy(&finished, &mut finished_copy);
        let node_shifts = self.couple_node.encode(finished, rows, command_buffer)?;
        let child_shifts = self.couple_child.encode(finished_copy, rows, command_buffer)?;
        Ok((node_shifts, child_shifts))
    }

    fn encode_attention(
        &self,
        qkv: &B::ScratchBuffer,
        relations: &B::ScratchBuffer,
        attended: &mut B::ScratchBuffer,
        rows: u32,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) {
        self.attention.encode(qkv, relations, &self.relation_bias, attended, rows, command_buffer);
    }

    /// The layers with every layer norm fused into the dense layer after it (and SiLU into the up projection): the
    /// residual stream alternates between two buffers, since every column block of a fused kernel reads the old one.
    fn encode_fused(
        &self,
        fused: &FusedNorms<B>,
        mut hidden: B::ScratchBuffer,
        relations: &B::ScratchBuffer,
        rows: u32,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<(B::ScratchBuffer, B::ScratchBuffer), ConfidenceHeadError<B>> {
        let width = self.config.model_dim;
        let mut residual =
            command_buffer.allocate_scratch_for_shape(&[rows, width], DATA_TYPE).map_err(ConfidenceHeadError::Backend)?;
        let mut next_residual =
            command_buffer.allocate_scratch_for_shape(&[rows, width], DATA_TYPE).map_err(ConfidenceHeadError::Backend)?;
        for (index, layer) in self.layers.iter().enumerate() {
            let (scales, biases, epsilon, scale_offset) = affine(&layer.attention_norm)?;
            let (weights, weight_biases) = &fused.qkv[index];
            let mut qkv = command_buffer
                .allocate_scratch_for_shape(&[rows, 3 * width], DATA_TYPE)
                .map_err(ConfidenceHeadError::Backend)?;
            let kernel = if index == 0 {
                &fused.first
            } else {
                &fused.attention
            };
            kernel.encode(
                &hidden,
                (index != 0).then_some(&residual),
                Some(&mut next_residual),
                scales,
                biases,
                weights,
                weight_biases,
                &mut qkv,
                None::<&mut B::ScratchBuffer>,
                rows,
                3 * width,
                epsilon,
                scale_offset,
                command_buffer,
            );
            std::mem::swap(&mut residual, &mut next_residual);
            let mut attended = command_buffer
                .allocate_scratch_for_shape(&[rows, width], DATA_TYPE)
                .map_err(ConfidenceHeadError::Backend)?;
            self.encode_attention(&qkv, relations, &mut attended, rows, command_buffer);
            let projected = match &fused.projections {
                Some(projections) => {
                    let (weights, weight_biases) = &projections.out[index];
                    let mut projected = command_buffer
                        .allocate_scratch_for_shape(&[rows, width], DATA_TYPE)
                        .map_err(ConfidenceHeadError::Backend)?;
                    projections.out_kernel.encode(
                        &attended,
                        weights,
                        weight_biases,
                        &mut projected,
                        rows,
                        width,
                        width,
                        command_buffer,
                    );
                    projected
                },
                None => layer.out.encode(attended, rows, command_buffer)?,
            };
            let (scales, biases, epsilon, scale_offset) = affine(&layer.mlp_norm)?;
            let (weights, weight_biases) = &fused.up[index];
            let mut raised = command_buffer
                .allocate_scratch_for_shape(&[rows, self.config.hidden_dim], DATA_TYPE)
                .map_err(ConfidenceHeadError::Backend)?;
            fused.mlp.encode(
                &projected,
                Some(&residual),
                Some(&mut next_residual),
                scales,
                biases,
                weights,
                weight_biases,
                &mut raised,
                None::<&mut B::ScratchBuffer>,
                rows,
                self.config.hidden_dim,
                epsilon,
                scale_offset,
                command_buffer,
            );
            std::mem::swap(&mut residual, &mut next_residual);
            hidden = match &fused.projections {
                Some(projections) => {
                    let (weights, weight_biases) = &projections.down[index];
                    let mut lowered = command_buffer
                        .allocate_scratch_for_shape(&[rows, width], DATA_TYPE)
                        .map_err(ConfidenceHeadError::Backend)?;
                    projections.down_kernel.encode(
                        &raised,
                        weights,
                        weight_biases,
                        &mut lowered,
                        rows,
                        width,
                        self.config.hidden_dim,
                        command_buffer,
                    );
                    lowered
                },
                None => layer.down.encode(raised, rows, command_buffer)?,
            };
        }
        let (scales, biases, epsilon, scale_offset) = affine(&self.final_norm)?;
        let shifts_width = fused.shifts_width;
        let mut node_shifts = command_buffer
            .allocate_scratch_for_shape(&[rows, shifts_width], DATA_TYPE)
            .map_err(ConfidenceHeadError::Backend)?;
        let mut child_shifts = command_buffer
            .allocate_scratch_for_shape(&[rows, shifts_width], DATA_TYPE)
            .map_err(ConfidenceHeadError::Backend)?;
        fused.last.encode(
            &hidden,
            Some(&residual),
            None::<&mut B::ScratchBuffer>,
            scales,
            biases,
            &fused.couple.0,
            &fused.couple.1,
            &mut node_shifts,
            Some(&mut child_shifts),
            rows,
            2 * shifts_width,
            epsilon,
            scale_offset,
            command_buffer,
        );
        Ok((node_shifts, child_shifts))
    }
}

fn affine<B: Backend>(
    norm: &Normalization<B>,
) -> Result<(&B::GlobalGpuBuffer, &B::GlobalGpuBuffer, f32, f32), ConfidenceHeadError<B>> {
    match norm.affine() {
        (Some(scales), Some(biases), epsilon, scale_offset) => Ok((scales, biases, epsilon, scale_offset)),
        _ => Err(ConfidenceHeadError::UnsupportedShape("a fused tree layer norm without scales or biases".into())),
    }
}

/// The raw weights and biases of a full-precision dense layer stored output-major, or None for other formats.
async fn dense_parameters<B: Backend>(
    parameter_tree: &ParameterTree<'_, B>,
    inputs: u32,
    outputs: u32,
) -> Result<Option<(B::GlobalGpuBuffer, B::GlobalGpuBuffer)>, ConfidenceHeadError<B>> {
    let weights_tree = parameter_tree.subtree("weights");
    match weights_tree.metadata::<AnyWeightMatrixSpec>("spec")? {
        AnyWeightMatrixSpec::FullPrecisionSpec(spec) if spec.layout == Layout::OutputInput => {},
        _ => return Ok(None),
    }
    let weights = weights_tree.read_buffer("weights", &[outputs, inputs], DATA_TYPE).await?;
    let biases = parameter_tree.read_buffer("biases", &[outputs], DATA_TYPE).await?;
    Ok(Some((weights, biases)))
}

/// Whether the fused kernels can run the tree block: they multiply on the matrix unit only, and need width 256,
/// full-layer upcast norms with mean, scales and biases, and output widths that are multiples of 64.
fn supports_fused_norms(
    capabilities: DeviceCapabilities,
    head_config: &ConfidenceHeadConfig,
    config: &ConfidenceHeadTreeAttentionConfig,
) -> bool {
    let norm: &NormalizationConfig = &head_config.norm_config;
    let (width, hidden, shifts) = (config.model_dim, config.hidden_dim, head_config.model_dim);
    capabilities.contains(DeviceCapabilities::MATRIX_UNIT)
        && width == FUSED_WIDTH
        && config.num_layers != 0
        && (3 * width).is_multiple_of(64)
        && hidden.is_multiple_of(64)
        && shifts.is_multiple_of(64)
        && norm.upcast_mode == UpcastMode::FullLayer
        && norm.subtract_mean
        && norm.has_scale
        && norm.has_biases
}

impl<B: Backend> FusedNorms<B> {
    /// The fused path's parameters and kernels, when the device and the tree block's shape support them and its dense
    /// layers are stored in full precision; the separate layers run otherwise.
    async fn load(
        head_config: &ConfidenceHeadConfig,
        config: &ConfidenceHeadTreeAttentionConfig,
        parameter_tree: &ParameterTree<'_, B>,
        context: &B::Context,
    ) -> Result<Option<Self>, ConfidenceHeadError<B>> {
        if !supports_fused_norms(context.device_capabilities(), head_config, config) {
            return Ok(None);
        }
        let (width, hidden, shifts) = (config.model_dim, config.hidden_dim, head_config.model_dim);
        let mut qkv = Vec::with_capacity(config.num_layers as usize);
        let mut up = Vec::with_capacity(config.num_layers as usize);
        for index in 0..config.num_layers {
            let layer = parameter_tree.subtree("layers").subtree(&index.to_string());
            let (Some(qkv_parameters), Some(up_parameters)) = (
                dense_parameters(&layer.subtree("qkv"), width, 3 * width).await?,
                dense_parameters(&layer.subtree("up"), width, hidden).await?,
            ) else {
                return Ok(None);
            };
            qkv.push(qkv_parameters);
            up.push(up_parameters);
        }
        // the down projection's K partitions as the Gemm plans them for ~100-row trees: one per 256 inputs, up to two
        let down_partitions = hidden / PARTITION_INPUTS;
        let mut projections = (hidden.is_multiple_of(PARTITION_INPUTS) && (1..=2).contains(&down_partitions))
            .then(|| (Vec::new(), Vec::new()));
        if let Some((out, down)) = projections.as_mut() {
            for index in 0..config.num_layers {
                let layer = parameter_tree.subtree("layers").subtree(&index.to_string());
                match (
                    dense_parameters(&layer.subtree("out"), width, width).await?,
                    dense_parameters(&layer.subtree("down"), hidden, width).await?,
                ) {
                    (Some(out_parameters), Some(down_parameters)) => {
                        out.push(out_parameters);
                        down.push(down_parameters);
                    },
                    _ => break,
                }
            }
        }
        let projections = match projections {
            Some((out, down)) if out.len() == config.num_layers as usize => {
                let gemm = |partitions| {
                    <B::Kernels as Kernels>::ConfidenceHeadTreeGemmKernel::new(context, partitions)
                        .map_err(ConfidenceHeadError::Backend)
                };
                Some(Projections {
                    out: out.into_boxed_slice(),
                    down: down.into_boxed_slice(),
                    out_kernel: gemm(1)?,
                    down_kernel: gemm(down_partitions)?,
                })
            },
            _ => None,
        };
        let (Some(node), Some(child)) = (
            dense_parameters(&parameter_tree.subtree("couple_node"), width, shifts).await?,
            dense_parameters(&parameter_tree.subtree("couple_child"), width, shifts).await?,
        ) else {
            return Ok(None);
        };
        let element = DATA_TYPE.size_in_bytes();
        let weight_bytes = (shifts * width) as usize * element;
        let bias_bytes = shifts as usize * element;
        let mut couple_weights = context.create_buffer_gpu(2 * weight_bytes).map_err(ConfidenceHeadError::Backend)?;
        let mut couple_biases = context.create_buffer_gpu(2 * bias_bytes).map_err(ConfidenceHeadError::Backend)?;
        let mut command_buffer = context
            .create_command_buffer(Some("confidence head coupling"), None)
            .map_err(ConfidenceHeadError::Backend)?;
        command_buffer.encode_copy(&node.0, (&mut couple_weights).subrange_mut(..weight_bytes));
        command_buffer.encode_copy(&child.0, (&mut couple_weights).subrange_mut(weight_bytes..));
        command_buffer.encode_copy(&node.1, (&mut couple_biases).subrange_mut(..bias_bytes));
        command_buffer.encode_copy(&child.1, (&mut couple_biases).subrange_mut(bias_bytes..));
        command_buffer.end_encoding().submit().wait_until_completed().await.map_err(ConfidenceHeadError::Backend)?;
        let kernel = |residual_add, copy_shortcut, activate, split| {
            <B::Kernels as Kernels>::ConfidenceHeadTreeNormGemmKernel::new(
                context,
                residual_add,
                copy_shortcut,
                activate,
                split,
            )
            .map_err(ConfidenceHeadError::Backend)
        };
        Ok(Some(Self {
            qkv: qkv.into_boxed_slice(),
            up: up.into_boxed_slice(),
            projections,
            couple: (couple_weights, couple_biases),
            shifts_width: shifts,
            first: kernel(false, true, false, false)?,
            attention: kernel(true, true, false, false)?,
            mlp: kernel(true, true, true, false)?,
            last: kernel(true, false, false, true)?,
        }))
    }
}

#[cfg(test)]
#[path = "../../../unit/encodable_block/confidence_head_fused_norms_test.rs"]
mod tests;
