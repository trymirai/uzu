//! Quantized matmul over cold weights on the path a loaded model takes, from decode to prefill batch sizes.
//!
//! The GEMV and Qwen3 benches feed row-major weights and BF16 activations. A loaded model relays W4 weights and packs
//! activations first, which selects other kernels. Each case prints its weight bytes and the kernel it runs, so that
//! `bytes / time` gives effective bandwidth. `formal/UzuSpec/Roofline.lean` has the bounds these are compared with.
//!
//! All iterations write one output, so each waits for the one before it like consecutive layers do. With separate
//! outputs, dispatches without a split over K would overlap while those with one wait for their own reduce.
use std::{cell::LazyCell, time::Duration};

use criterion::{BenchmarkId, Criterion, Throughput};
use futures::executor::block_on;
use half::bf16;
use uzu_engine_macros::uzu_bench;

use crate::{
    backends::{
        common::{
            Backend, BufferMut, BufferRef, CommandBufferEncoding, CommandBufferExecutable, CommandBufferPending,
            Context,
            gpu_types::{hadamard_order::HADAMARD_TRANSFORM_BLOCK_SIZE, quantization_method::QuantizationMethod},
            kernel::{
                ActivationTransform,
                matmul::{
                    ActivationFormat, MatmulA, MatmulArguments, MatmulKernel, MatmulOutput, MatmulShape,
                    packed_half_bytes,
                },
            },
        },
        metal::{
            Metal,
            command_buffer::MetalCommandBufferEncoding,
            context::MetalContext,
            gpu_types::gemm::GemmTiling,
            kernel::matmul::{
                MatmulMetalKernel,
                gemm::{GemmEngine, GemmPlan},
                matmul_dispatch::MatmulDispatch,
            },
        },
    },
    data_type::DataType,
    tests::{
        cold_pool::copy_count,
        helpers::{create_buffer, create_buffer_with_data},
        matmul::{QuantBuffers, QuantInput, iter_encode_loop, quant_arguments},
        util::shared_metal_context,
    },
};

type Buffer = <Metal as Backend>::GlobalGpuBuffer;
type Arguments<'a> = MatmulArguments<'a, Metal, &'a Buffer, &'a Buffer, &'a mut Buffer, &'a Buffer>;

const COLD_BYTES: usize = 256 << 20;
const MAX_BATCH: u32 = 256;
const BATCHES: [u32; 11] = [1, 4, 8, 9, 12, 16, 24, 32, 64, 128, MAX_BATCH];
const SHAPES: [(u32, u32); 3] = [(4096, 14336), (2048, 8192), (4096, 4096)];

#[derive(Clone, Copy)]
enum Path {
    Selected,
    /// A plan the policy could choose: a taller block streams the weights fewer times and pads more rows.
    Forced(GemmTiling, u32),
    /// Two dispatches of the packed 8-row kernel, which today stops at 8 rows.
    PackedTwice,
}

fn paths(
    batch: u32,
    bits: u32,
) -> &'static [Path] {
    use GemmTiling::{
        Tile8x32x32_Simdgroups1x1 as Tile8, Tile8x32x64_Simdgroups1x1x4 as Packed8,
        Tile16x32x32_Simdgroups2x1 as Tile16, Tile32x32x32_Simdgroups2x2 as Tile32,
        Tile64x64x32_Simdgroups2x2 as Tile64,
    };
    use Path::{Forced, PackedTwice, Selected};
    match (batch, bits) {
        (8, 4) => &[Selected, Forced(Packed8, 2), Forced(Packed8, 4)],
        (16, 4) => &[Selected, Forced(Tile16, 1), Forced(Tile16, 2), Forced(Tile16, 4), Forced(Tile16, 8), PackedTwice],
        (9..=16, _) => &[Selected, Forced(Tile16, 2), Forced(Tile16, 4), Forced(Tile16, 8)],
        (17..=32, _) => &[
            Selected,
            Forced(Tile8, 1),
            Forced(Tile8, 2),
            Forced(Tile16, 4),
            Forced(Tile16, 8),
            Forced(Tile32, 1),
            Forced(Tile32, 2),
            Forced(Tile32, 4),
            Forced(Tile32, 8),
        ],
        (33..=64, _) => {
            &[Selected, Forced(Tile16, 4), Forced(Tile32, 4), Forced(Tile64, 1), Forced(Tile64, 2), Forced(Tile64, 4)]
        },
        _ => &[Selected],
    }
}

struct Fixture {
    input: QuantInput<bf16>,
    copies: Vec<QuantBuffers<Metal, bf16>>,
    output: Buffer,
    next: usize,
    packed: Option<Packed>,
}

struct Packed {
    block_k: u32,
    bits: u32,
    /// Blocks of up to 8 rows.
    blocks: Vec<(u32, Buffer)>,
}

impl Packed {
    fn block(
        &self,
        index: usize,
    ) -> MatmulA<&Buffer> {
        MatmulA::PackedHalf {
            values: &self.blocks[index].1,
            block_k: self.block_k,
            bits: self.bits,
        }
    }
}

impl Fixture {
    fn new(
        context: &MetalContext,
        matmul: &MatmulMetalKernel,
        (k, n): (u32, u32),
        (group_size, bits, method): (u32, u32, QuantizationMethod),
    ) -> Self {
        let input = QuantInput::<bf16>::new(MAX_BATCH, k, n, group_size, bits, method, 42).with_group_output();
        let input = match bits {
            8 => input.with_signed_weight_codes(),
            _ => input,
        };
        let copies = (0..copy_count(COLD_BYTES, input.weight_buffer_bytes()))
            .map(|_| {
                let mut buffers = QuantBuffers::<Metal, bf16>::allocate(context, &input);
                let shape = MatmulShape::from_arguments(&quant_arguments(&mut buffers, &input));
                buffers.weights_layout = matmul.optimize_weights_layout(&shape, &mut buffers.w, context).unwrap().0;
                buffers
            })
            .collect();
        Self {
            output: create_buffer::<Metal, bf16>(context, (MAX_BATCH * n) as usize),
            input,
            copies,
            next: 0,
            packed: None,
        }
    }

    /// Switches to `batch` rows and prepares its activations the way the input transform does.
    fn set_batch(
        &mut self,
        context: &MetalContext,
        matmul: &MatmulMetalKernel,
        batch: u32,
        path: Path,
    ) {
        self.input.m = match path {
            Path::PackedTwice => 8,
            _ => batch,
        };
        self.packed = None;
        let buffers = &mut self.copies[0];
        let layout = buffers.weights_layout;
        let shape = MatmulShape::from_arguments(&quant_arguments(buffers, &self.input));
        self.input.m = batch;
        let prepared = matmul.activation_preparation(&shape, layout, context);
        let format = matmul.select_activation_format(&shape, layout, prepared, context);
        let ActivationFormat::PackedHalf {
            block_k,
            bits,
        } = format
        else {
            return;
        };
        let k = self.input.k;
        let transform =
            ActivationTransform::<Metal>::quantize(context, DataType::BF16, HADAMARD_TRANSFORM_BLOCK_SIZE, format)
                .unwrap();
        let factors = create_buffer_with_data::<Metal, u32>(context, &vec![0; k as usize / 32]);
        let mut command_buffer = context.create_command_buffer(None, None).unwrap();
        let blocks = (0..batch)
            .step_by(8)
            .map(|first_row| {
                let rows = (batch - first_row).min(8);
                let mut packed =
                    create_buffer::<Metal, u32>(context, packed_half_bytes(k, block_k, bits) / size_of::<u32>());
                let source = buffers.x.subrange((first_row * k) as usize * size_of::<bf16>()..);
                transform.encode_pack_half(source, &mut packed, Some(&factors), rows, k, &mut command_buffer);
                (rows, packed)
            })
            .collect();
        block_on(command_buffer.end_encoding().submit().wait_until_completed()).unwrap();
        self.packed = Some(Packed {
            block_k,
            bits,
            blocks,
        });
    }

    fn next_arguments(&mut self) -> Arguments<'_> {
        self.next = (self.next + 1) % self.copies.len();
        let mut arguments = quant_arguments(&mut self.copies[self.next], &self.input);
        arguments.output.values = &mut self.output;
        if let Some(packed) = &self.packed {
            arguments.a = packed.block(0);
        }
        arguments
    }

    fn encode_packed_blocks(
        &mut self,
        matmul: &MatmulMetalKernel,
        command_buffer: &mut MetalCommandBufferEncoding,
    ) {
        self.next = (self.next + 1) % self.copies.len();
        let packed = self.packed.as_ref().unwrap();
        let row_bytes = self.input.n as usize * size_of::<bf16>();
        for (index, (rows, _)) in packed.blocks.iter().enumerate() {
            let arguments = quant_arguments(&mut self.copies[self.next], &self.input);
            let block = MatmulArguments {
                a: packed.block(index),
                b: arguments.b,
                b_leading_dimension: None,
                b_transpose: true,
                output: MatmulOutput::new(
                    (&mut self.output).subrange_mut(index * 8 * row_bytes..),
                    arguments.output.ops,
                ),
                gather: arguments.gather,
                m: *rows,
                n: self.input.n,
                k: self.input.k,
            };
            matmul.encode(block, command_buffer).unwrap();
        }
    }
}

#[uzu_bench]
fn bench_roofline(mut c: Criterion) {
    let context = LazyCell::new(shared_metal_context);
    let matmul =
        LazyCell::new(|| MatmulMetalKernel::new(&context, DataType::BF16, DataType::BF16, DataType::BF16).unwrap());
    for (label, format) in [
        ("ScaleBias_gs64_4b", (64, 4, QuantizationMethod::ScaleBias)),
        ("Sym_gs64_8b", (64, 8, QuantizationMethod::ScaleSymmetric)),
    ] {
        for (k, n) in SHAPES {
            let mut fixture = LazyCell::new(|| Fixture::new(&context, &matmul, (k, n), format));
            let mut group = c.benchmark_group(format!("Metal/Kernel/Roofline/{label}_K{k}_N{n}"));
            group.sample_size(20).warm_up_time(Duration::from_millis(200)).measurement_time(Duration::from_millis(500));
            for batch in BATCHES {
                group.throughput(Throughput::Elements(2 * u64::from(batch) * u64::from(k) * u64::from(n)));
                for &path in paths(batch, format.1) {
                    let name = match path {
                        Path::Selected => "selected".into(),
                        Path::Forced(tiling, split_k) => format!("{tiling:?}_split{split_k}"),
                        Path::PackedTwice => "packed_twice".into(),
                    };
                    group.bench_function(BenchmarkId::new(&name, batch), |bencher| {
                        let fixture = LazyCell::force_mut(&mut fixture);
                        fixture.set_batch(&context, &matmul, batch, path);
                        let layout = fixture.copies[0].weights_layout;
                        let shape = MatmulShape::from_arguments(&fixture.next_arguments());
                        let kernel = match matmul.select_dispatch(&shape, layout, &context) {
                            MatmulDispatch::Gemv(gemv) => format!("GEMV rows={}", gemv.input_row_tile()),
                            MatmulDispatch::Gemm(plan) => format!("{plan:?}"),
                        };
                        println!(
                            "ROOFLINE {label}_K{k}_N{n}/{name}/{batch} bytes={} layout={layout:?} packed={} {kernel}",
                            fixture.input.weight_buffer_bytes(),
                            fixture.packed.is_some()
                        );
                        iter_encode_loop::<Metal, _>(&context, bencher, |command_buffer| match path {
                            Path::Selected => matmul.encode(fixture.next_arguments(), command_buffer).unwrap(),
                            Path::Forced(tiling, split_k) => {
                                let plan = GemmPlan {
                                    engine: GemmEngine::Simdgroup,
                                    tiling,
                                    split_k,
                                };
                                matmul.gemm.encode_plan(fixture.next_arguments(), plan, command_buffer).unwrap();
                            },
                            Path::PackedTwice => fixture.encode_packed_blocks(&matmul, command_buffer),
                        });
                    });
                }
            }
        }
    }
}
