use std::array::from_fn;

use half::{bf16, f16};
use uzu_engine_macros::uzu_test;

use crate::{
    backends::common::{
        Backend, BufferMut, Context, Kernels,
        kernel::matmul::{
            MatmulA, MatmulArguments, MatmulB, MatmulDOps, MatmulGather, MatmulKernel, MatmulOutput,
            TailBitingEncoding, TrellisEncoding,
        },
    },
    data_type::DataType,
    tests::helpers::{
        buffer_to_vec, create_buffer, create_buffer_with_data, create_context, for_each_backend, submit_command_buffer,
    },
};

// One xorshift run of two tiles per rate. Each row is (levels - center) @ [1, 3, ..., 63] from the encoder's unpacker.
#[rustfmt::skip]
const PROJECTIONS: [(f32, [i32; 16]); 7] = [
    (1.5, [-9738, -15183, -10428, 5792, 4153, -20697, 17128, 17406, -1511, 10686, -953, 13814, -11105, -7634, 5551, -16504]),
    (2.0, [-19406, 5575, -19156, 637, -240, -11379, 3133, 15107, 1830, 4509, -91, -17961, -9545, 3240, -1260, -9646]),
    (2.5, [-6510, 11535, -7689, -16371, -7119, -3238, -7054, 12344, -5832, -5748, -9982, -1550, 8377, 2193, 378, -2305]),
    (3.0, [6809, -19827, -9798, -22722, 9992, 15881, 13025, 6130, -10336, 7456, 8475, -7391, 7485, -4179, -9929, 2434]),
    (3.5, [1064, 6918, -7134, -1819, 7908, 576, 4225, -4693, -6564, 541, 3804, 5842, -5537, -562, -3157, -7509]),
    (4.0, [-3880, -2703, 1210, -2593, 6449, 6221, -6046, -4852, -473, 4953, 4760, -5710, -4524, 3240, 2721, -5440]),
    (5.0, [5701, 5516, 8960, -5558, -7575, 3967, 5007, -9271, -3636, 494, -4295, -4734, 1091, -312, -3921, -276]),
];

fn projection_run(encoding: TailBitingEncoding) -> Vec<u32> {
    let mut state = 0x12345678u32;
    (0..encoding.layout.code_words(16, 32))
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state
        })
        .collect()
}

fn check_projection<B: Backend, const M: usize, const K: usize>() {
    let context = create_context::<B>();
    let kernel =
        <B::Kernels as Kernels<B>>::MatmulKernel::new(&context, DataType::BF16, DataType::BF16, DataType::BF16)
            .unwrap();
    const N: usize = 48;
    let row_scales: [f16; N] = from_fn(|r| f16::from_f32(1.0 / (1 << (r % 4)) as f32));
    let scales = create_buffer_with_data::<B, _>(&context, &row_scales);
    let mut x = vec![bf16::ZERO; M * K];
    for (i, row) in x.as_chunks_mut::<K>().0.iter_mut().enumerate() {
        for (j, value) in row[..32].iter_mut().enumerate() {
            *value = bf16::from_f32(((2 * j + 1) << (i % 3)) as f32);
        }
    }
    let input = create_buffer_with_data::<B, _>(&context, &x);
    for (bits, expected) in PROJECTIONS {
        let encoding = TailBitingEncoding::joined(bits, 1.0 / 32.0).unwrap();
        let run = projection_run(encoding);
        let mut words = vec![0; encoding.layout.code_words(N as u32, K as u32) as usize];
        for block in words.chunks_exact_mut(run.len() * K / 32) {
            block[..run.len()].copy_from_slice(&run);
        }
        let codes = create_buffer_with_data::<B, _>(&context, &words);
        let mut output = create_buffer::<B, bf16>(&context, M * N);
        let args = MatmulArguments {
            a: MatmulA::full_precision(&input),
            b: MatmulB::Trellis {
                codes: &codes,
                row_scales: &scales,
                encoding: TrellisEncoding::TailBiting(encoding),
            },
            b_leading_dimension: None,
            b_transpose: true,
            output: MatmulOutput::new(&mut output, MatmulDOps::none()),
            gather: None::<MatmulGather<&B::GlobalGpuBuffer>>,
            m: M as u32,
            n: N as u32,
            k: K as u32,
        };
        let mut cb = context.create_command_buffer(None, None).unwrap();
        kernel.encode(args, &mut cb).unwrap();
        submit_command_buffer(cb);
        let actual = buffer_to_vec::<B, bf16>(&context, &output);
        for (token, row) in actual.as_chunks::<N>().0.iter().enumerate() {
            for (r, &value) in row.iter().enumerate() {
                let dot = (expected[r % 16] << (token % 3)) as f32;
                let reference = bf16::from_f32(dot * encoding.params.code_scale * row_scales[r].to_f32());
                assert_eq!(value, reference, "{bits} bpw, M={M}, token {token}, row {r}");
            }
        }
    }
}

#[uzu_test]
fn tail_biting_matches_the_encoder() {
    for_each_backend!(|B| check_projection::<B, 1, 32>());
}

#[uzu_test]
fn tail_biting_batched_matches_the_encoder_across_k_partitions() {
    for_each_backend!(|B| {
        check_projection::<B, 8, 128>();
        check_projection::<B, 8, 192>();
        check_projection::<B, 8, 256>();
        check_projection::<B, 8, 384>();
        check_projection::<B, 8, 512>();
        check_projection::<B, 32, 512>();
        check_projection::<B, 67, 512>();
        check_projection::<B, 300, 512>();
    });
}

fn check_strided_projection<B: Backend>(tiles: usize) {
    let context = create_context::<B>();
    let encoding = TailBitingEncoding::joined(5.0, 1.0 / 16.0).unwrap();
    // With a zero coarse path, all-zero and all-one
    // fine codes give -73.0 and -45.0 respectively before scaling.
    let words = encoding.layout.code_words(16, 16) as usize;
    let mut codes = vec![0u32; 2 * tiles * words];
    for tile in [1, 2, tiles] {
        codes[tile * words + 16..(tile + 1) * words].fill(u32::MAX);
    }
    let scales: [f16; 32] = from_fn(|r| f16::from_f32((r + 1) as f32 / 32.0));
    let codes = create_buffer_with_data::<B, _>(&context, &codes);
    let row_scales = create_buffer_with_data::<B, _>(&context, &scales);
    let kernel =
        <B::Kernels as Kernels<B>>::MatmulKernel::new(&context, DataType::BF16, DataType::BF16, DataType::BF16)
            .unwrap();

    let mut x = vec![[bf16::ZERO; 16]; 1 + 49 * tiles];
    x[0].fill(bf16::NAN);
    for (token, row) in x[1..].chunks_exact_mut(tiles).enumerate() {
        for (block, values) in row[..3].iter_mut().enumerate() {
            values.fill(bf16::from_f32(((token + 1) << block) as f32));
        }
    }
    let input = create_buffer_with_data::<B, _>(&context, x.as_flattened());
    for (m, n) in [(5, 17), (5, 32), (9, 17), (19, 32), (49, 17)] {
        let mut output = create_buffer_with_data::<B, _>(&context, &vec![bf16::ONE; m * 64]);
        let mut cb = context.create_command_buffer(None, None).unwrap();
        let args = MatmulArguments {
            a: MatmulA::FullPrecision {
                values: &input,
                offset: 16 * size_of::<bf16>(),
            },
            b: MatmulB::Trellis {
                codes: &codes,
                row_scales: &row_scales,
                encoding: TrellisEncoding::TailBiting(encoding),
            },
            b_leading_dimension: None,
            b_transpose: true,
            output: MatmulOutput {
                values: (&mut output)
                    .subrange_mut(16 * size_of::<bf16>()..(16 + (m - 1) * 64 + n as usize) * size_of::<bf16>()),
                row_stride: Some(64),
                ops: MatmulDOps::none(),
            },
            gather: None::<MatmulGather<&B::GlobalGpuBuffer>>,
            m: m as u32,
            n,
            k: (tiles * 16) as u32,
        };
        kernel.encode(args, &mut cb).unwrap();
        submit_command_buffer(cb);

        let result = buffer_to_vec::<B, bf16>(&context, &output);
        for (token, row) in result.as_chunks::<64>().0.iter().enumerate() {
            assert_eq!(row[..16], [bf16::ONE; 16]);
            assert!(row[16 + n as usize..].iter().all(|&v| v == bf16::ONE));
            for (r, &scale) in scales[..n as usize].iter().enumerate() {
                let dot = if r < 16 {
                    -73.0 - 6.0 * 45.0
                } else {
                    -45.0 - 6.0 * 73.0
                };
                let expected = bf16::from_f32(dot * (token + 1) as f32 * scale.to_f32());
                assert_eq!(row[16 + r], expected, "token {token}, output {r}");
            }
        }
    }
}

#[uzu_test]
fn tail_biting_bf16_projects_into_a_strided_slice() {
    for_each_backend!(|B| {
        check_strided_projection::<B>(3);
        check_strided_projection::<B>(32);
    });
}
