use std::{slice::from_ref, sync::OnceLock};

use crate::{
    backends::{
        common::{
            Backend, BufferMut, BufferRef, CommandBufferEncoding,
            kernel::{
                ActivationQuantization, ActivationTransform,
                kernel_cache::{KernelCache, get_or_try_init},
                matmul::{
                    ActivationFormat, MatmulA, MatmulArguments, MatmulB, MatmulShape, TrellisEncoding, TrellisLayout,
                },
            },
        },
        metal::{
            Metal,
            command_buffer::MetalCommandBufferEncoding,
            gpu_types::gemm::{GemmAlignment, GemmTiling, TRELLIS_DECODE_MAX_BATCH},
            kernel::{
                GemmTailBitingDecodeMetalKernel, GemmTrellisDecodeMetalKernel, GemmTrellisMetalKernel,
                GemmTrellisReduceMetalKernel,
                matmul::{
                    MatmulMetalError,
                    gemm::{GemmEngine, GemmPlan},
                },
            },
        },
    },
    data_type::DataType,
};

const MAX_TRACKED_ROWS: u32 = 64;
const TAIL_BITING_PANELS: [u32; 4] = [1, 8, 32, 64];
const LANE_COLUMNS: u32 = 16;
const MAX_CENTERED_WEIGHT: u32 = 57;
const MAX_ACTIVATION: u32 = 128;
const DECODE_MAX_EXACT_K: u32 =
    ((1 << 24) - 1) / (LANE_COLUMNS * MAX_CENTERED_WEIGHT * MAX_ACTIVATION) * 32 * LANE_COLUMNS;

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct DecodeTile {
    tokens: u32,
    full: bool,
    gathered: bool,
}

fn specialization_constants(layout: TrellisLayout) -> (bool, u32, u32, u32, u32, u32) {
    match layout {
        TrellisLayout::Open(t) => (false, t.vector_width, t.transition_bits, t.restart_columns.unwrap_or(0), 0, 0),
        TrellisLayout::TailBiting(t) => (true, 0, 0, 0, t.coarse_bits, t.fine_bits),
    }
}

#[derive(Default)]
pub struct TrellisGemm {
    kernels: KernelCache<(GemmTiling, TrellisLayout, GemmAlignment, bool, bool), GemmTrellisMetalKernel>,
    decode_kernels: KernelCache<(TrellisLayout, DecodeTile), GemmTrellisDecodeMetalKernel>,
    tail_biting_decode_kernels: KernelCache<(TrellisLayout, DecodeTile), GemmTailBitingDecodeMetalKernel>,
    pair_rows: OnceLock<ActivationTransform<Metal>>,
    reduce_kernels: [OnceLock<GemmTrellisReduceMetalKernel>; 2],
}

impl TrellisGemm {
    pub fn encode_plan(
        &self,
        arguments: MatmulArguments<
            '_,
            Metal,
            impl BufferRef<Metal>,
            impl BufferRef<Metal>,
            impl BufferMut<Metal>,
            impl BufferRef<Metal>,
        >,
        shape: MatmulShape,
        plan: GemmPlan,
        command_buffer: &mut MetalCommandBufferEncoding,
    ) -> Result<(), MatmulMetalError> {
        let unsupported = || MatmulMetalError::UnsupportedLayout {
            path: "GemmTrellis",
        };
        let MatmulB::Trellis {
            codes,
            row_scales,
            encoding,
        } = arguments.b
        else {
            return Err(unsupported());
        };
        let (m, n, k) = (shape.m, shape.n, shape.k);
        let gather = arguments.gather;
        let output_stride = arguments.output.checked_row_stride(n)?;
        if plan.engine == GemmEngine::Simdgroup
            && m > 1
            && !shape.gathered
            && let (
                TrellisEncoding::TailBiting(_),
                MatmulA::FullPrecision {
                    values,
                    offset,
                },
            ) = (encoding, &arguments.a)
        {
            let pair_rows = get_or_try_init(&self.pair_rows, || {
                ActivationTransform::quantize(command_buffer.context(), DataType::BF16, 0, ActivationFormat::PairedRows)
            })?;
            let a = pair_rows.prepare_quantized(
                values.subrange(*offset..),
                None::<&<Metal as Backend>::ScratchBuffer>,
                m,
                k,
                command_buffer,
            )?;
            return self.encode_plan(
                MatmulArguments {
                    a: a.as_ref(),
                    b: arguments.b,
                    b_leading_dimension: arguments.b_leading_dimension,
                    b_transpose: arguments.b_transpose,
                    output: arguments.output,
                    gather,
                    m,
                    n,
                    k,
                },
                shape,
                plan,
                command_buffer,
            );
        }
        let (tiling, split_k) = (plan.tiling, plan.split_k);
        if !arguments.b_transpose
            || arguments.b_leading_dimension.is_some()
            || !shape.d_transform.is_empty()
            || (split_k > 1 && !n.is_multiple_of(4))
        {
            return Err(unsupported());
        }
        let (activations, column_group_sums, activation_scales, codebook, tail_params) = match (encoding, arguments.a) {
            (
                TrellisEncoding::Open(t),
                MatmulA::OpenTrellis {
                    values,
                    column_group_sums,
                    scales,
                },
            ) => {
                if shape.gathered && k > DECODE_MAX_EXACT_K {
                    return Err(unsupported());
                }
                (values.subrange(..), Some(column_group_sums), Some(scales), Some(t.codebook), None)
            },
            (
                TrellisEncoding::TailBiting(t),
                MatmulA::FullPrecision {
                    values,
                    offset,
                },
            ) if !shape.gathered && k.is_multiple_of(16) => {
                (values.subrange(offset..), None, None, None, Some(t.params))
            },
            (
                TrellisEncoding::TailBiting(t),
                MatmulA::PairedRows {
                    values,
                },
            ) if plan.engine == GemmEngine::Simdgroup && !shape.gathered && k.is_multiple_of(16) => {
                (values.subrange(..), None, None, None, Some(t.params))
            },
            (
                TrellisEncoding::TailBiting(t),
                MatmulA::Int8Symmetric {
                    values,
                    group_sums: Some(sums),
                    scales,
                    quantization,
                },
            ) if plan.engine == GemmEngine::Mxu
                && !shape.gathered
                && k.is_multiple_of(16)
                && Some(quantization) == ActivationQuantization::per_row(k) =>
            {
                (values.subrange(..), Some(sums), Some(scales), None, Some(t.params))
            },
            _ => return Err(unsupported()),
        };
        let layout = encoding.layout();
        let (tail_biting, vector_width, transition_bits, restart_columns, coarse_bits, fine_bits) =
            specialization_constants(layout);
        let use_decode = plan.engine == GemmEngine::Simdgroup
            && (tail_biting || (m <= TRELLIS_DECODE_MAX_BATCH && k <= DECODE_MAX_EXACT_K));
        // Gathered rows are decoded per output element, so the plan's tiling does not apply.
        if shape.gathered || use_decode {
            let tokens = if shape.gathered {
                1
            } else if tail_biting {
                TAIL_BITING_PANELS.into_iter().find(|&panel| m <= panel).unwrap_or(64)
            } else {
                m
            };
            let tile = DecodeTile {
                tokens,
                full: m.is_multiple_of(tokens) && n.is_multiple_of(16) && k.is_multiple_of(64),
                gathered: shape.gathered,
            };
            if let Some(params) = tail_params {
                let kernel = self.tail_biting_decode_kernels.get_or_try_insert((layout, tile), || {
                    GemmTailBitingDecodeMetalKernel::new(
                        command_buffer.context(),
                        tile.tokens,
                        tile.full,
                        coarse_bits,
                        fine_bits,
                    )
                })?;
                let element = DataType::BF16.size_in_bytes() as u64;
                let rows =
                    (m <= MAX_TRACKED_ROWS).then_some((u64::from(n) * element, u64::from(output_stride) * element));
                command_buffer.with_write_rows(rows, |encoder| {
                    kernel.encode(
                        activations,
                        codes,
                        row_scales,
                        params,
                        arguments.output.values,
                        m,
                        k,
                        n,
                        output_stride,
                        encoder,
                    );
                });
                return Ok(());
            }
            let (Some(column_group_sums), Some(activation_scales), Some(codebook)) =
                (column_group_sums, activation_scales, codebook)
            else {
                return Err(unsupported());
            };
            let kernel = self.decode_kernels.get_or_try_insert((layout, tile), || {
                GemmTrellisDecodeMetalKernel::new(
                    command_buffer.context(),
                    tile.tokens,
                    tile.full,
                    tile.gathered,
                    vector_width,
                    transition_bits,
                    restart_columns,
                )
            })?;
            kernel.encode(
                activations,
                column_group_sums,
                activation_scales,
                codes,
                row_scales,
                codebook,
                gather.map(|g| g.indices),
                gather.map(|g| g.first_row),
                gather.map(|g| g.row_count),
                arguments.output.values,
                m,
                k,
                n,
                output_stride,
                command_buffer,
            );
            return Ok(());
        }

        let mxu = plan.engine == GemmEngine::Mxu;
        let (params, alignment) = plan.params(shape, output_stride);
        let int8 = shape.a_is_quantized();
        let half_m = tail_biting
            && mxu
            && ((tiling.block_m() == 16 && m <= 8)
                || (tiling.block_m() == 64 && tiling.simdgroups_m() == 1 && m <= 32));
        let key = (tiling, layout, alignment, int8, half_m);
        let kernel = self.kernels.get_or_try_insert(key, || {
            GemmTrellisMetalKernel::new(
                command_buffer.context(),
                tiling,
                mxu,
                tail_biting,
                int8,
                alignment,
                half_m,
                vector_width,
                transition_bits,
                restart_columns,
                coarse_bits,
                fine_bits,
            )
        })?;
        macro_rules! encode_gemm {
            ($destination:expr) => {
                kernel.encode(
                    activations,
                    column_group_sums,
                    activation_scales,
                    codes,
                    row_scales,
                    codebook,
                    tail_params,
                    $destination,
                    from_ref(&params),
                    split_k,
                    command_buffer,
                )
            };
        }
        if split_k == 1 {
            encode_gemm!(arguments.output.values);
            return Ok(());
        }

        let partial_count = split_k as usize * m as usize * n as usize;
        let mut partial_sums = command_buffer.allocate_scratch(partial_count * size_of::<i32>())?;
        encode_gemm!(&mut partial_sums);
        let reduce_kernel = get_or_try_init(&self.reduce_kernels[usize::from(tail_biting)], || {
            GemmTrellisReduceMetalKernel::new(command_buffer.context(), tail_biting)
        })?;
        reduce_kernel.encode(
            &partial_sums,
            column_group_sums.filter(|_| !tail_biting),
            activation_scales.filter(|_| !tail_biting),
            (!tail_biting).then_some(row_scales),
            codebook,
            arguments.output.values,
            m,
            n,
            split_k,
            output_stride,
            command_buffer,
        );
        Ok(())
    }
}
