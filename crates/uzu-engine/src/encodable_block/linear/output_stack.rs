use std::ops::Range;

use crate::{
    backends::common::{
        Backend, BufferMut, BufferRef, CommandBufferEncoding, Context, CpuBuffer, GlobalBufferCpuGpu, Kernels,
        gpu_types::hadamard_order::HADAMARD_TRANSFORM_BLOCK_SIZE,
        kernel::{
            ActivationTransform, GatherVocabularyLogitsKernel, MapTokenIdsKernel,
            activation_transform::SUPPORTED_HADAMARD_BLOCK_SIZES,
            matmul::{ActivationFormat, MatmulA, MatmulGather},
        },
    },
    config::weight_matrix::{
        AnyWeightMatrixSpec,
        hybrid_spec::{AnyIncoherenceProcessorSpec, HybridSpec, IncoherenceProcessingMode},
    },
    data_type::DataType,
    encodable_block::{
        linear::{
            InputAccess, InputPreparationMode, InputRhtParameters, Linear, LinearBlockError, LinearEncodeError,
            LinearInput, LinearInputPreparation, LinearMatmul, OutputBasis,
            input_preparation::{InputPreparation, OpenTrellisPreparation, ScalarPreparation},
        },
        signs::load_legacy_signs,
    },
    safetensors::{ParameterLoaderError, ParameterTree},
};

struct Part<B: Backend> {
    matrix: LinearMatmul<B>,
    rows: Range<u32>,
    preparation: InputPreparation<B>,
    rotation: Option<usize>,
}

pub enum OutputRows<I> {
    Prefix(u32),
    Gather {
        indices: I,
        count: u32,
    },
}

struct OutputRotation<B: Backend> {
    rows: Range<u32>,
    transform: ActivationTransform<B>,
    signs: B::GlobalGpuBuffer,
    biases: Option<B::GlobalGpuBuffer>,
}

impl<B: Backend> OutputRotation<B> {
    fn new(
        rows: Range<u32>,
        size: u32,
        data_type: DataType,
        signs: B::GlobalGpuBuffer,
        biases: Option<(B::GlobalGpuBuffer, DataType)>,
        context: &B::Context,
    ) -> Result<Self, LinearBlockError<B>> {
        let (biases, bias_data_type) = biases.unzip();
        Ok(Self {
            rows,
            transform: ActivationTransform::output_rht(context, data_type, bias_data_type, size, true)
                .map_err(LinearBlockError::Backend)?,
            signs,
            biases,
        })
    }

    async fn load_packed(
        rows: Range<u32>,
        size: u32,
        data_type: DataType,
        bias_data_type: DataType,
        tree: &ParameterTree<'_, B>,
        bias_tree: Option<&ParameterTree<'_, B>>,
        context: &B::Context,
    ) -> Result<Self, LinearBlockError<B>> {
        let channels = rows.end - rows.start;
        if !SUPPORTED_HADAMARD_BLOCK_SIZES.contains(&size) || !channels.is_multiple_of(size) {
            return Err(LinearBlockError::UnsupportedConfiguration(format!(
                "Hadamard block size {size} for output dimension {channels}"
            )));
        }
        let signs = tree.read_buffer("incoherence_signs.output_signs", &[channels / 32], DataType::U32).await?;
        let biases = match bias_tree {
            Some(tree) => Some((tree.read_buffer("biases", &[channels], bias_data_type).await?, bias_data_type)),
            None => None,
        };
        Self::new(rows, size, data_type, signs, biases, context)
    }
}

pub struct OutputStack<B: Backend> {
    parts: Box<[Part<B>]>,
    row_positions: Option<RowPositions<B>>,
    data_type: DataType,
    output_dim: u32,
    output_rotations: Box<[OutputRotation<B>]>,
}

impl<B: Backend> OutputStack<B> {
    pub async fn load(
        input_dim: u32,
        output_dim: u32,
        weights_data_type: DataType,
        input_data_type: DataType,
        output_data_type: DataType,
        spec: AnyWeightMatrixSpec,
        tree: &ParameterTree<'_, B>,
        bias_tree: Option<&ParameterTree<'_, B>>,
        mode: InputPreparationMode,
        input_access: InputAccess,
        output_basis: OutputBasis,
        context: &B::Context,
    ) -> Result<(Self, Option<LinearInputPreparation<B>>), LinearBlockError<B>> {
        let keep_rotated = matches!(output_basis, OutputBasis::Rotated);
        if keep_rotated
            && !matches!(&spec,
            AnyWeightMatrixSpec::HybridSpec(HybridSpec {
                incoherence_spec: Some(AnyIncoherenceProcessorSpec::HadamardSpec(hadamard)), ..
            }) if hadamard.processing_mode == IncoherenceProcessingMode::InputOutput)
        {
            return Err(LinearBlockError::UnsupportedConfiguration("expected input-output Hadamard transform".into()));
        }
        let mut loaded_rotations = Vec::new();
        let mut loaded_kronecker = Vec::new();
        let mut shared_rotation = None;
        let mut kronecker = None;
        let mut output_factors = None;
        let mut quantized_tree = None;
        let spec = match spec {
            AnyWeightMatrixSpec::HybridSpec(HybridSpec {
                quantization_spec,
                incoherence_spec: Some(AnyIncoherenceProcessorSpec::KroneckerSpec(processor)),
                ..
            }) if processor.processing_mode == IncoherenceProcessingMode::Input => {
                kronecker = Some(
                    OpenTrellisPreparation::load(
                        input_dim,
                        weights_data_type,
                        input_data_type,
                        output_data_type,
                        bias_tree.is_some(),
                        &quantization_spec,
                        tree,
                        &mut loaded_kronecker,
                        context,
                    )
                    .await?,
                );
                quantized_tree = Some(tree.subtree("quantized"));
                *quantization_spec
            },
            AnyWeightMatrixSpec::HybridSpec(HybridSpec {
                quantization_spec,
                incoherence_spec: Some(AnyIncoherenceProcessorSpec::HadamardSpec(hadamard)),
                ..
            }) if matches!(
                hadamard.processing_mode,
                IncoherenceProcessingMode::Input | IncoherenceProcessingMode::InputOutput
            ) =>
            {
                let size = hadamard.block_size;
                if hadamard.processing_mode == IncoherenceProcessingMode::InputOutput {
                    if size != HADAMARD_TRANSFORM_BLOCK_SIZE {
                        return Err(LinearBlockError::UnsupportedConfiguration(format!(
                            "Hadamard block size {size} for input dimension {input_dim}"
                        )));
                    }
                    if keep_rotated {
                        tree.ignore("incoherence_signs.output_signs", &[output_dim], DataType::I32)?;
                    } else {
                        output_factors =
                            Some(load_legacy_signs(tree, "incoherence_signs.output_signs", output_dim, context).await?);
                    }
                }
                shared_rotation =
                    Some(InputRhtParameters::load(input_dim, size, false, tree, &mut loaded_rotations, context).await?);
                quantized_tree = Some(tree.subtree("quantized"));
                *quantization_spec
            },
            spec => spec,
        };
        let tree = quantized_tree.as_ref().unwrap_or(tree);
        let row_positions = if matches!(&spec, AnyWeightMatrixSpec::OutputStackSpec(stack) if stack.has_row_positions) {
            let rows = RowPositions::<B>::read(tree, output_dim).await?;
            Some(RowPositions::new(&rows, output_data_type, context)?)
        } else {
            None
        };
        let (specs, stacked) = match spec {
            AnyWeightMatrixSpec::OutputStackSpec(stack) => (stack.into_parts(output_dim)?, true),
            spec => (vec![(0..output_dim, spec)], false),
        };
        if stacked && bias_tree.is_some() {
            return Err(LinearBlockError::UnsupportedConfiguration("stacked linear biases".into()));
        }
        let mut output_rotations = Vec::new();
        if stacked && let Some(signs) = output_factors.take() {
            output_rotations.push(OutputRotation::new(
                0..output_dim,
                HADAMARD_TRANSFORM_BLOCK_SIZE,
                output_data_type,
                signs,
                None,
                context,
            )?);
        }
        let shared_output_rotation = !output_rotations.is_empty();
        let mode = if stacked {
            InputPreparationMode::InLinear
        } else {
            mode
        };
        let mut input_preparation = None;
        let mut parts = Vec::with_capacity(specs.len());
        for (index, (rows, spec)) in specs.into_iter().enumerate() {
            let part_tree = stacked.then(|| tree.subtree(&format!("parts.{index}")));
            let tree = part_tree.as_ref().unwrap_or(tree);
            let has_quantized_tree = matches!(spec, AnyWeightMatrixSpec::HybridSpec(_));
            let mut part_bias_tree = bias_tree;
            let (spec, hadamard, part_kronecker) = match spec {
                AnyWeightMatrixSpec::HybridSpec(HybridSpec {
                    quantization_spec,
                    incoherence_spec: Some(AnyIncoherenceProcessorSpec::PackedHadamardSpec(p)),
                    ..
                }) => {
                    if keep_rotated {
                        return Err(LinearBlockError::UnsupportedConfiguration(
                            "rotated output basis is not supported for packed Hadamard".into(),
                        ));
                    }
                    if p.processing_mode != IncoherenceProcessingMode::Input {
                        if row_positions.is_some() || shared_output_rotation {
                            return Err(LinearBlockError::UnsupportedConfiguration(
                                "part output rotation requires ordered rows without a shared output rotation".into(),
                            ));
                        }
                        let rotation = OutputRotation::load_packed(
                            rows.clone(),
                            p.block_size,
                            output_data_type,
                            weights_data_type,
                            tree,
                            part_bias_tree.take(),
                            context,
                        )
                        .await?;
                        output_rotations.push(rotation);
                    }
                    let input =
                        (p.processing_mode != IncoherenceProcessingMode::Output).then_some((p.block_size, true));
                    (*quantization_spec, input, None)
                },
                AnyWeightMatrixSpec::HybridSpec(HybridSpec {
                    quantization_spec,
                    incoherence_spec: Some(AnyIncoherenceProcessorSpec::HadamardSpec(hadamard)),
                    ..
                }) if hadamard.processing_mode == IncoherenceProcessingMode::Input => {
                    (*quantization_spec, Some((hadamard.block_size, false)), None)
                },
                AnyWeightMatrixSpec::HybridSpec(HybridSpec {
                    quantization_spec,
                    incoherence_spec: Some(AnyIncoherenceProcessorSpec::KroneckerSpec(processor)),
                    ..
                }) if processor.processing_mode == IncoherenceProcessingMode::Input => {
                    if shared_rotation.is_some() {
                        return Err(LinearBlockError::UnsupportedConfiguration(
                            "part Kronecker rotation cannot be combined with shared rotation".into(),
                        ));
                    }
                    let preparation = OpenTrellisPreparation::load(
                        input_dim,
                        weights_data_type,
                        input_data_type,
                        output_data_type,
                        bias_tree.is_some(),
                        &quantization_spec,
                        tree,
                        &mut loaded_kronecker,
                        context,
                    )
                    .await?;
                    (*quantization_spec, None, Some(preparation))
                },
                spec => (spec, None, None),
            };
            let kronecker = part_kronecker.or_else(|| kronecker.clone());
            if matches!(spec, AnyWeightMatrixSpec::QtipGaussianSpec(_)) && kronecker.is_none() {
                return Err(LinearBlockError::UnsupportedConfiguration(
                    "Open trellis weights require Kronecker input preparation".into(),
                ));
            }
            let rotation = if let Some((size, packed)) = hadamard {
                if shared_rotation.is_some() || kronecker.is_some() {
                    return Err(LinearBlockError::UnsupportedConfiguration(
                        "part input Hadamard cannot be combined with shared rotation".into(),
                    ));
                }
                Some(InputRhtParameters::load(input_dim, size, packed, tree, &mut loaded_rotations, context).await?)
            } else {
                shared_rotation
            };
            let rht = rotation.map(|index| &loaded_rotations[index].0);
            let quantized_tree = has_quantized_tree.then(|| tree.subtree("quantized"));
            let tree = quantized_tree.as_ref().unwrap_or(tree);
            let mut matrix = LinearMatmul::load(
                input_dim,
                rows.end - rows.start,
                weights_data_type,
                input_data_type,
                output_data_type,
                spec,
                output_factors.take(),
                tree,
                part_bias_tree,
                context,
            )
            .await?;
            let format = matrix.prepare_activation(context).map_err(LinearBlockError::Backend)?;
            // The fused gated activation only reduces within a SIMD group.
            let row_wide =
                format == ActivationFormat::PairedRows || matches!(format, ActivationFormat::Int8(q) if q.is_per_row());
            let use_external = rht.is_some()
                && !row_wide
                && matches!(mode,
                    InputPreparationMode::AllowExternal { allow_quantized_activations }
                        if allow_quantized_activations || format == ActivationFormat::Bf16);
            if use_external || matches!(mode, InputPreparationMode::InLinearWithMetadata) {
                input_preparation = rht.map(|rht| LinearInputPreparation {
                    rht: InputRhtParameters {
                        hadamard_size: rht.hadamard_size,
                        signs: rht.signs.clone(),
                    },
                    activation_format: format,
                });
            }
            let (rht, format) = if use_external {
                (None, ActivationFormat::Bf16)
            } else {
                (rht, format)
            };
            let preparation = if let Some(trellis) = kronecker {
                InputPreparation::OpenTrellis(trellis)
            } else {
                ScalarPreparation::new(
                    input_dim,
                    input_data_type,
                    rht,
                    format,
                    !stacked && matches!(input_access, InputAccess::MayOverwrite),
                    context,
                )
                .map(InputPreparation::Scalar)
                .map_err(LinearBlockError::Backend)?
            };
            parts.push(Part {
                matrix,
                rows,
                preparation,
                rotation,
            });
        }
        Ok((
            Self {
                parts: parts.into_boxed_slice(),
                row_positions,
                data_type: output_data_type,
                output_dim,
                output_rotations: output_rotations.into_boxed_slice(),
            },
            input_preparation,
        ))
    }
}

impl<B: Backend> OutputStack<B> {
    pub fn encode_input(
        &self,
        input: MatmulA<impl BufferRef<B>>,
        batch_dim: u32,
        rows: OutputRows<impl BufferRef<B>>,
        command_buffer: &mut B::Encoder,
    ) -> Result<B::ScratchBuffer, LinearEncodeError<B>> {
        if !self.output_rotations.is_empty() && !matches!(rows, OutputRows::Prefix(count) if count == self.output_dim) {
            return Err(LinearEncodeError::UnsupportedInput("output rotation requires full, ordered output"));
        }
        let command_buffer = &mut *command_buffer.debug_group("linear projection");
        let mut output = match (&self.row_positions, rows) {
            (Some(positions), OutputRows::Prefix(count)) => {
                let packed = self.project(
                    input,
                    batch_dim,
                    OutputRows::<&B::ScratchBuffer>::Prefix(self.output_dim),
                    command_buffer,
                )?;
                positions
                    .gather_logits(&packed, batch_dim, count, self.data_type, command_buffer)
                    .map_err(LinearEncodeError::Backend)?
            },
            (
                Some(positions),
                OutputRows::Gather {
                    indices,
                    count,
                },
            ) => {
                let ids = positions
                    .map_ids(indices, batch_dim * count, command_buffer)
                    .map_err(LinearEncodeError::Backend)?;
                self.project(
                    input,
                    batch_dim,
                    OutputRows::Gather {
                        indices: &ids,
                        count,
                    },
                    command_buffer,
                )?
            },
            (None, rows) => self.project(input, batch_dim, rows, command_buffer)?,
        };
        self.rotate_output(&mut output, batch_dim, command_buffer);
        Ok(output)
    }

    fn project(
        &self,
        input: MatmulA<impl BufferRef<B>>,
        batch_dim: u32,
        rows: OutputRows<impl BufferRef<B>>,
        command_buffer: &mut B::Encoder,
    ) -> Result<B::ScratchBuffer, LinearEncodeError<B>> {
        let output_dim = match rows {
            OutputRows::Prefix(count)
            | OutputRows::Gather {
                count,
                ..
            } => count,
        };
        let mut output = command_buffer
            .allocate_scratch_for_shape(&[batch_dim, output_dim], self.data_type)
            .map_err(LinearEncodeError::Backend)?;
        let mut prepared: Vec<(&InputPreparation<B>, Option<usize>, ActivationFormat, LinearInput<B>)> = Vec::new();
        // All inputs first: a part that waits for its own input would make the parts after it wait too.
        let mut projections = Vec::with_capacity(self.parts.len());
        for part in &self.parts {
            let (column, column_count, gather) = match rows {
                OutputRows::Gather {
                    indices,
                    ..
                } => (
                    0,
                    output_dim,
                    Some(MatmulGather {
                        indices,
                        first_row: part.rows.start,
                        row_count: part.rows.end - part.rows.start,
                    }),
                ),
                OutputRows::Prefix(_) if part.rows.start < output_dim => {
                    (part.rows.start, part.rows.end.min(output_dim) - part.rows.start, None)
                },
                OutputRows::Prefix(_) => break,
            };
            let format = part.preparation.select_format(ActivationFormat::OpenTrellis, || {
                if gather.is_none() && !part.preparation.is_identity() && matches!(input, MatmulA::FullPrecision { .. })
                {
                    part.matrix.select_activation_format(batch_dim, Some(column_count), command_buffer.context())
                } else {
                    ActivationFormat::Bf16
                }
            });
            let index = if let MatmulA::FullPrecision {
                values,
                offset,
            } = input
            {
                if let Some(index) = prepared.iter().position(|(preparation, rotation, f, _)| {
                    preparation.shares_input(&part.preparation) && *rotation == part.rotation && *f == format
                }) {
                    Some(index)
                } else if let Some(values) = part
                    .preparation
                    .prepare(values.subrange(offset..), batch_dim, format, command_buffer)
                    .map_err(LinearEncodeError::Backend)?
                {
                    prepared.push((&part.preparation, part.rotation, format, values));
                    Some(prepared.len() - 1)
                } else {
                    None
                }
            } else if part.preparation.requires_full_precision() {
                return Err(LinearEncodeError::UnsupportedInput(
                    "stacked input rotations require full-precision input",
                ));
            } else {
                None
            };
            projections.push((part, column, column_count, gather, index));
        }
        for (part, column, column_count, gather, index) in projections {
            if let Some(index) = index {
                part.matrix.encode_columns(
                    prepared[index].3.as_ref(),
                    batch_dim,
                    &mut output,
                    column,
                    column_count,
                    output_dim,
                    gather,
                    command_buffer,
                )?;
            } else {
                part.matrix.encode_columns(
                    input,
                    batch_dim,
                    &mut output,
                    column,
                    column_count,
                    output_dim,
                    gather,
                    command_buffer,
                )?;
            }
        }
        Ok(output)
    }

    fn rotate_output(
        &self,
        output: &mut B::ScratchBuffer,
        batch_dim: u32,
        command_buffer: &mut B::Encoder,
    ) {
        for rotation in &self.output_rotations {
            let element = self.data_type.size_in_bytes();
            let size = rotation.rows.end - rotation.rows.start;
            let first_byte = rotation.rows.start as usize * element;
            let written_bytes = ((batch_dim as usize - 1) * self.output_dim as usize + size as usize) * element;
            rotation.transform.encode_fp_strided(
                (&mut *output).subrange_mut(first_byte..first_byte + written_bytes),
                Some(&rotation.signs),
                rotation.biases.as_ref(),
                batch_dim,
                size,
                self.output_dim,
                command_buffer,
            );
        }
    }
}

impl<B: Backend> Linear<B> for OutputStack<B> {
    fn encode_input(
        &self,
        input: LinearInput<B>,
        batch_dim: u32,
        command_buffer: &mut B::Encoder,
    ) -> Result<B::ScratchBuffer, LinearEncodeError<B>> {
        if let [part] = &*self.parts
            && self.row_positions.is_none()
            && part.preparation.supports_owned_input()
        {
            let command_buffer = &mut *command_buffer.debug_group("linear projection");
            let input = match input {
                MatmulA::FullPrecision {
                    values,
                    offset,
                } if !part.preparation.is_identity() => {
                    let format = part.preparation.select_format(ActivationFormat::OpenTrellis, || {
                        part.matrix.select_activation_format(batch_dim, None, command_buffer.context())
                    });
                    part.preparation
                        .prepare_owned(values, offset, batch_dim, format, command_buffer)
                        .map_err(LinearEncodeError::Backend)?
                },
                input => input,
            };
            let mut output = part.matrix.encode_input(input, batch_dim, command_buffer)?;
            self.rotate_output(&mut output, batch_dim, command_buffer);
            Ok(output)
        } else {
            OutputStack::encode_input(
                self,
                input.as_ref(),
                batch_dim,
                OutputRows::<&B::ScratchBuffer>::Prefix(self.output_dim),
                command_buffer,
            )
        }
    }

    fn select_activation_format(
        &self,
        batch_dim: u32,
        output_dim: Option<u32>,
        context: &B::Context,
    ) -> ActivationFormat {
        match &*self.parts {
            [part] => part.preparation.select_format(ActivationFormat::Bf16, || {
                part.matrix.select_activation_format(batch_dim, output_dim, context)
            }),
            _ => ActivationFormat::Bf16,
        }
    }
}

#[derive(derive_more::Debug, thiserror::Error)]
pub enum RowPositionsError<B: Backend> {
    #[error("row_positions must be a permutation of the stack rows")]
    InvalidPermutation,
    #[error(transparent)]
    Parameter(#[from] ParameterLoaderError<B>),
    #[error("Backend error: {0}")]
    Backend(#[source] B::Error),
}

pub struct RowPositions<B: Backend> {
    pub row_positions: B::GlobalGpuBuffer,
    pub size: u32,
    map: <B::Kernels as Kernels<B>>::MapTokenIdsKernel,
    gather: <B::Kernels as Kernels<B>>::GatherVocabularyLogitsKernel,
}

impl<B: Backend> RowPositions<B> {
    pub async fn read(
        tree: &ParameterTree<'_, B>,
        size: u32,
    ) -> Result<Box<[u32]>, RowPositionsError<B>> {
        let rows = tree.read_slice::<u32>("row_positions", &[size]).await?;
        let mut seen = vec![false; rows.len()];
        for &row in &rows {
            let Some(used) = seen.get_mut(row as usize) else {
                return Err(RowPositionsError::InvalidPermutation);
            };
            if std::mem::replace(used, true) {
                return Err(RowPositionsError::InvalidPermutation);
            }
        }
        Ok(rows)
    }

    pub fn new(
        rows: &[u32],
        data_type: DataType,
        context: &B::Context,
    ) -> Result<Self, RowPositionsError<B>> {
        let mut positions = context.create_buffer_cpu_gpu(size_of_val(rows)).map_err(RowPositionsError::Backend)?;
        positions.copyin(rows);
        Ok(Self {
            row_positions: positions.handoff().map_err(RowPositionsError::Backend)?,
            size: rows.len() as u32,
            map: <B::Kernels as Kernels<B>>::MapTokenIdsKernel::new(context).map_err(RowPositionsError::Backend)?,
            gather: <B::Kernels as Kernels<B>>::GatherVocabularyLogitsKernel::new(context, data_type)
                .map_err(RowPositionsError::Backend)?,
        })
    }

    pub fn map_ids(
        &self,
        ids: impl BufferRef<B>,
        count: u32,
        cb: &mut B::Encoder,
    ) -> Result<B::ScratchBuffer, B::Error> {
        assert!(ids.size() >= count as usize * size_of::<u32>());
        let mut mapped = cb.allocate_scratch_for_shape(&[count], DataType::U32)?;
        self.map.encode(ids, &self.row_positions, &mut mapped, count, self.size, cb);
        Ok(mapped)
    }

    pub fn gather_logits(
        &self,
        packed: &B::ScratchBuffer,
        batch: u32,
        columns: u32,
        data_type: DataType,
        cb: &mut B::Encoder,
    ) -> Result<B::ScratchBuffer, B::Error> {
        let mut logits = cb.allocate_scratch_for_shape(&[batch, columns], data_type)?;
        self.gather.encode(packed, &self.row_positions, &mut logits, self.size, columns, batch, cb);
        Ok(logits)
    }
}
