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

// Lalamo #437 (1953ede6), one xorshift tile per rate. Each row is
// (decode_tiles(tile, rate) - center) @ [1, 3, ..., 31] before scaling.
#[rustfmt::skip]
const PROJECTIONS: [(f32, [i16; 16]); 9] = [
    (1.0, [1887, 2554, 3146, 998, 4478, 7089, -2195, -6969, 1964, -4649, -7757, 3528, 377, -1298, -5849, -1834]),
    (1.5, [-3558, 1659, -3788, 7919, 322, -455, 1101, -8300, -1815, -1650, 5517, 6955, -64, 3211, 4738, 5107]),
    (2.0, [-573, -1463, -3415, -10355, 1441, 913, -365, 2088, 7667, -200, -3179, 422, 2990, 2359, 281, 7264]),
    (2.5, [1166, -5543, 4045, -6411, -249, 437, -1148, 1435, 2317, 2795, -6754, -911, -676, -1327, -1246, 1681]),
    (3.0, [-3515, 4829, 2145, 479, 2498, 8168, 6688, 2898, -8, -866, 3465, -4226, 216, -1385, 3492, -3311]),
    (3.5, [822, 41, -149, 361, -716, 2071, 166, -715, 448, 32, 261, -306, -446, -724, -190, -35]),
    (4.0, [229, 165, 789, 158, 134, -379, 178, 197, 497, 209, 831, -420, -259, 66, -170, 1121]),
    (5.0, [1184, 256, 4102, 1823, -840, -2629, 1628, 619, 777, -457, 2197, -721, -1122, -344, -978, 4101]),
    (6.0, [3360, -851, 3714, 1030, 475, -4020, 2386, 974, 726, -1285, 3764, -2026, 139, -2193, -981, 4144]),
];

fn projection_tile(encoding: TailBitingEncoding) -> Vec<u32> {
    let mut state = 0x12345678u32;
    (0..encoding.layout.code_words(16, 16))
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
    let tiles = K / 16;
    let selected_tile = |token: usize| (token * 5) % tiles;
    let row_scales: [f16; N] = from_fn(|r| f16::from_f32(1.0 / (1 << (r % 4)) as f32));
    let scales = create_buffer_with_data::<B, _>(&context, &row_scales);
    let mut x = vec![bf16::ZERO; M * K];
    for (i, row) in x.as_chunks_mut::<K>().0.iter_mut().enumerate() {
        for j in 0..16 {
            row[selected_tile(i) * 16 + j] = bf16::from_f32((2 * j + 1) as f32);
        }
    }
    let input = create_buffer_with_data::<B, _>(&context, &x);
    for (bits, expected) in PROJECTIONS {
        let encoding = TailBitingEncoding::new(bits, 1.0 / 32.0).unwrap();
        let tile = projection_tile(encoding);
        let mut words = vec![0; tile.len() * tiles * (N / 16)];
        for (i, block) in words.chunks_exact_mut(tile.len()).enumerate() {
            if i % 3 != 0 {
                block.copy_from_slice(&tile);
            }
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
                let tile_index = (r / 16) * tiles + selected_tile(token);
                let dot = if tile_index % 3 == 0 {
                    -256.0 * encoding.params.center
                } else {
                    f32::from(expected[r % 16])
                };
                let reference = bf16::from_f32(dot * encoding.params.code_scale * row_scales[r].to_f32());
                assert_eq!(value, reference, "{bits} bpw, M={M}, token {token}, row {r}");
            }
        }
    }
}

#[uzu_test]
fn tail_biting_matches_lalamo() {
    for_each_backend!(|B| check_projection::<B, 1, 16>());
}

#[uzu_test]
fn tail_biting_batched_matches_lalamo_across_k_partitions() {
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
    let encoding = TailBitingEncoding::new(5.0, 1.0 / 16.0).unwrap();
    // With a zero coarse path, all-zero and all-one
    // fine codes give -114.5 and -65.5 respectively before scaling.
    let words = encoding.layout.code_words(16, 16) as usize;
    let mut codes = vec![0u32; 2 * tiles * words];
    for tile in [1, tiles - 1, tiles] {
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
        for (block, tile) in [0, 1, tiles - 1].into_iter().enumerate() {
            row[tile].fill(bf16::from_f32(((token + 1) << block) as f32));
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
                    -114.5 - 6.0 * 65.5
                } else {
                    -65.5 - 6.0 * 114.5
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
        // More than 16 activation sums, including a nonzero tail on partial output tiles.
        check_strided_projection::<B>(18 * 32);
    });
}
