use std::ops::Range;

use crate::{
    backends::common::{
        Backend, BufferMut, BufferRef, CommandBufferEncoding, Context, CpuBuffer, Encoder, GlobalBufferCpuGpu, Kernels,
        kernel::matmul::{
            MatmulA, MatmulArguments, MatmulB, MatmulDOps, MatmulGather, MatmulKernel, MatmulOutput,
            tail_biting_trellis::{
                GEMV_MAX_ROWS, TailBitingTrellisCode, TailBitingTrellisKernel, TailBitingTrellisMatrix,
            },
        },
    },
    config::weight_matrix::{AnyWeightMatrixSpec, tail_biting_trellis_spec::TailBitingTrellisSpec},
    data_type::DataType,
    encodable_block::linear::{
        Linear, LinearBlockError, LinearEncodeError, LinearInput, LinearMatmul, LinearMatmulError,
    },
    safetensors::ParameterTree,
};

enum PartWeights<B: Backend> {
    TailBitingTrellis {
        codes: B::GlobalGpuBuffer,
        row_scales: B::GlobalGpuBuffer,
        output_signs: B::GlobalGpuBuffer,
        code: TailBitingTrellisCode,
        code_scale: f32,
    },
    Dense(LinearMatmul<B>),
}

pub(super) struct TailBitingTrellisLinear<B: Backend> {
    kernel: <B::Kernels as Kernels<B>>::TailBitingTrellisKernel,
    gemm: <B::Kernels as Kernels<B>>::MatmulKernel,
    input_signs: B::GlobalGpuBuffer,
    input_dim: u32,
    output_dim: u32,
    parts: Box<[(Range<u32>, PartWeights<B>)]>,
}

pub(super) fn has_tail_biting_trellis_rows(spec: &AnyWeightMatrixSpec) -> bool {
    match spec {
        AnyWeightMatrixSpec::OutputStackSpec(stack) => {
            stack.parts.iter().any(|part| TailBitingTrellisSpec::from_hybrid(&part.spec).is_some())
        },
        spec => TailBitingTrellisSpec::from_hybrid(spec).is_some(),
    }
}

impl<B: Backend> TailBitingTrellisLinear<B> {
    pub(super) async fn load(
        input_dim: u32,
        output_dim: u32,
        spec: AnyWeightMatrixSpec,
        tree: &ParameterTree<'_, B>,
        context: &B::Context,
    ) -> Result<Self, LinearBlockError<B>> {
        let (specs, stacked) = match spec {
            AnyWeightMatrixSpec::OutputStackSpec(stack) => {
                if stack.has_row_positions {
                    return Err(LinearBlockError::UnsupportedConfiguration(
                        "tail-biting trellis stacks with row positions".into(),
                    ));
                }
                (stack.into_parts(output_dim)?, true)
            },
            spec => (vec![(0..output_dim, spec)], false),
        };
        let mut input_signs: Option<Box<[u32]>> = None;
        let mut parts = Vec::with_capacity(specs.len());
        for (index, (rows, spec)) in specs.into_iter().enumerate() {
            let part_tree = stacked.then(|| tree.subtree(&format!("parts.{index}")));
            let tree = part_tree.as_ref().unwrap_or(tree);
            let row_count = rows.end - rows.start;
            let weights = match TailBitingTrellisSpec::from_hybrid(&spec) {
                Some((spec, hadamard)) => {
                    spec.validate(hadamard, 1, row_count, input_dim)
                        .map_err(LinearBlockError::UnsupportedConfiguration)?;
                    let (code, code_scale) = (spec.bits_per_weight[0], spec.code_scales[0]);
                    let signs = tree.read_slice::<u32>("incoherence_signs.input_signs", &[input_dim / 32]).await?;
                    if let Some(shared) = &input_signs {
                        if *shared != signs {
                            return Err(LinearBlockError::UnsupportedConfiguration(
                                "trellis parts of one linear must share input signs".into(),
                            ));
                        }
                    } else {
                        input_signs = Some(signs);
                    }
                    let words = u32::try_from(code.matrix_words(row_count, input_dim))
                        .map_err(|_| LinearBlockError::UnsupportedConfiguration("codes exceed 2^32 words".into()))?;
                    PartWeights::TailBitingTrellis {
                        codes: tree.read_buffer("quantized.codes", &[words], DataType::U32).await?,
                        row_scales: tree.read_buffer("quantized.row_scales", &[row_count], DataType::F16).await?,
                        output_signs: tree
                            .read_buffer("incoherence_signs.output_signs", &[row_count / 32], DataType::U32)
                            .await?,
                        code,
                        code_scale,
                    }
                },
                None => PartWeights::Dense(
                    LinearMatmul::load(
                        input_dim,
                        row_count,
                        DataType::BF16,
                        DataType::BF16,
                        DataType::BF16,
                        spec,
                        None,
                        tree,
                        None,
                        context,
                    )
                    .await?,
                ),
            };
            parts.push((rows, weights));
        }
        let input_signs = input_signs.unwrap();
        let mut signs_buffer =
            context.create_buffer_cpu_gpu(size_of_val(&*input_signs)).map_err(LinearBlockError::Backend)?;
        signs_buffer.copyin(&input_signs);
        Ok(Self {
            kernel: <B::Kernels as Kernels<B>>::TailBitingTrellisKernel::new(context)
                .map_err(LinearBlockError::Backend)?,
            gemm: <B::Kernels as Kernels<B>>::MatmulKernel::new(
                context,
                DataType::BF16,
                DataType::BF16,
                DataType::BF16,
            )
            .map_err(LinearMatmulError::Matmul)?,
            input_signs: signs_buffer.handoff().map_err(LinearBlockError::Backend)?,
            input_dim,
            output_dim,
            parts: parts.into_boxed_slice(),
        })
    }
}

impl<B: Backend> Linear<B> for TailBitingTrellisLinear<B> {
    fn encode_input(
        &self,
        input: LinearInput<B>,
        batch_dim: u32,
        command_buffer: &mut Encoder<B>,
    ) -> Result<B::ScratchBuffer, LinearEncodeError<B>> {
        let MatmulA::FullPrecision {
            values,
            offset,
        } = input
        else {
            return Err(LinearEncodeError::UnsupportedInput("tail-biting trellis linears take bf16 input"));
        };
        let cb = &mut *command_buffer.debug_group("tail-biting trellis linear");
        let input = (&values).subrange(offset..);
        let (k, n) = (self.input_dim, self.output_dim);
        let mut output =
            cb.allocate_scratch_for_shape(&[batch_dim, n], DataType::BF16).map_err(LinearEncodeError::Backend)?;
        let mut rotated =
            cb.allocate_scratch_for_shape(&[batch_dim, k], DataType::BF16).map_err(LinearEncodeError::Backend)?;
        let mut sums =
            cb.allocate_scratch_for_shape(&[batch_dim, k / 32], DataType::F32).map_err(LinearEncodeError::Backend)?;
        self.kernel
            .encode_rotate_input(input, &self.input_signs, &mut rotated, &mut sums, batch_dim, k, cb)
            .map_err(LinearEncodeError::Backend)?;
        for (part_rows, weights) in &self.parts {
            let (column, rows) = (part_rows.start, part_rows.end - part_rows.start);
            let (matrix, output_signs) = match weights {
                PartWeights::Dense(matmul) => {
                    matmul.encode_columns(
                        MatmulA::full_precision(input),
                        batch_dim,
                        &mut output,
                        column,
                        rows,
                        n,
                        None::<MatmulGather<&B::ScratchBuffer>>,
                        cb,
                    )?;
                    continue;
                },
                PartWeights::TailBitingTrellis {
                    codes,
                    row_scales,
                    output_signs,
                    code,
                    code_scale,
                } => (
                    TailBitingTrellisMatrix {
                        codes,
                        row_scales,
                        code: *code,
                        code_scale: *code_scale,
                        rows,
                        columns: k,
                    },
                    output_signs,
                ),
            };
            let first_byte = column as usize * DataType::BF16.size_in_bytes();
            let part_output = first_byte
                ..first_byte + ((batch_dim as usize - 1) * n as usize + rows as usize) * DataType::BF16.size_in_bytes();
            if batch_dim <= GEMV_MAX_ROWS || self.kernel.gemv_takes_any_rows(k) {
                self.kernel
                    .encode_gemv(
                        matrix,
                        &rotated,
                        &sums,
                        output_signs,
                        output.subrange_mut(part_output),
                        batch_dim,
                        n,
                        cb,
                    )
                    .map_err(LinearEncodeError::Backend)?;
                continue;
            }
            let mut decoded =
                cb.allocate_scratch_for_shape(&[rows, k], DataType::BF16).map_err(LinearEncodeError::Backend)?;
            self.kernel.encode_decode(matrix, &mut decoded, cb).map_err(LinearEncodeError::Backend)?;
            self.gemm
                .encode(
                    MatmulArguments {
                        a: MatmulA::full_precision(&rotated),
                        b: MatmulB::full_precision(&decoded),
                        b_leading_dimension: None,
                        b_transpose: true,
                        output: MatmulOutput {
                            values: output.subrange_mut(part_output.clone()),
                            row_stride: Some(n),
                            ops: MatmulDOps::none(),
                        },
                        gather: None::<MatmulGather<&B::ScratchBuffer>>,
                        m: batch_dim,
                        n: rows,
                        k,
                    },
                    cb,
                )
                .map_err(LinearEncodeError::Matmul)?;
            self.kernel
                .encode_rotate_output(output.subrange_mut(part_output), output_signs, batch_dim, rows, n, cb)
                .map_err(LinearEncodeError::Backend)?;
        }
        Ok(output)
    }
}
