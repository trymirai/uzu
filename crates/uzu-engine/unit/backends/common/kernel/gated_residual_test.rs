#[cfg(backend = "metal")]
use futures::executor::block_on;
use half::bf16;
#[cfg(backend = "metal")]
use proptest::prelude::*;
#[cfg(backend = "metal")]
use rand::{RngExt, SeedableRng, rngs::SmallRng};
use uzu_engine_macros::uzu_test;

use crate::{
    backends::common::{
        Backend, Context, Kernels,
        kernel::{GatedResidualExpandKernel, GatedResidualWriteKernel},
    },
    tests::{
        assert::assert_eq_float,
        helpers::{
            buffer_to_vec, create_buffer, create_buffer_with_data, create_context, for_each_backend,
            submit_command_buffer,
        },
    },
};
#[cfg(backend = "metal")]
use crate::{
    backends::{
        common::{
            CommandBufferEncoding,
            gpu_types::gated_residual::{GatedResidualReadWeights, GatedResidualWeightsFormat},
            kernel::gated_residual::{GatedResidualPendingWrite, GatedResidualReadKernel},
        },
        cpu::Cpu,
        metal::Metal,
    },
    data_type::DataType,
};

#[cfg(backend = "metal")]
const QWEN4_NORM_EPSILON: f32 = 1e-6;
#[cfg(backend = "metal")]
const QWEN4_NORM_SCALE_OFFSET: f32 = 1.0;

#[cfg(backend = "metal")]
struct ReadCaseData {
    model_dim: u32,
    stream_count: u32,
    low_rank_dim: u32,
    batch_dim: u32,
    format: GatedResidualWeightsFormat,
    has_write_gate: bool,
    has_output_rht: bool,
    stream: Vec<bf16>,
    prev_write_gates: Option<Vec<f32>>,
    prev_update: Option<Vec<bf16>>,
    norm_scales: Vec<f32>,
    down_weights: Vec<u8>,
    down_scales: Option<Vec<bf16>>,
    down_input_signs: Option<Vec<u32>>,
    down_output_signs: Option<Vec<u32>>,
    up_weights: Vec<u8>,
    up_scales: Option<Vec<bf16>>,
    up_input_signs: Option<Vec<u32>>,
    up_output_signs: Option<Vec<u32>>,
    write_weights: Option<Vec<bf16>>,
    output_rht_signs: Option<Vec<u32>>,
}

#[cfg(backend = "metal")]
impl ReadCaseData {
    fn random(
        seed: u64,
        model_dim: u32,
        stream_count: u32,
        low_rank_dim: u32,
        batch_dim: u32,
        format: GatedResidualWeightsFormat,
        has_pending_write: bool,
        has_write_gate: bool,
        has_output_rht: bool,
    ) -> Self {
        let mut rng = SmallRng::seed_from_u64(seed);
        let stream_dim = (stream_count * model_dim) as usize;
        let low_rank = low_rank_dim as usize;

        let stream: Vec<bf16> =
            (0..batch_dim as usize * stream_dim).map(|_| bf16::from_f32(rng.random_range(-2.0f32..2.0))).collect();
        let prev_write_gates = has_pending_write
            .then(|| (0..batch_dim as usize * stream_count as usize).map(|_| rng.random_range(0.0f32..2.0)).collect());
        let prev_update = has_pending_write.then(|| {
            (0..batch_dim as usize * model_dim as usize)
                .map(|_| bf16::from_f32(rng.random_range(-1.0f32..1.0)))
                .collect()
        });
        let norm_scales: Vec<f32> = (0..stream_dim).map(|_| rng.random_range(-0.3f32..0.3)).collect();

        let random_signs =
            |rng: &mut SmallRng, len: usize| -> Vec<u32> { (0..len / 32).map(|_| rng.random()).collect() };

        let (
            down_weights,
            down_scales,
            down_input_signs,
            down_output_signs,
            up_weights,
            up_scales,
            up_input_signs,
            up_output_signs,
        ) = match format {
            GatedResidualWeightsFormat::Bf16 => {
                let down_bf16: Vec<bf16> =
                    (0..low_rank * stream_dim).map(|_| bf16::from_f32(rng.random_range(-0.04f32..0.04))).collect();
                let up_bf16: Vec<bf16> =
                    (0..stream_dim * low_rank).map(|_| bf16::from_f32(rng.random_range(-0.15f32..0.15))).collect();
                let to_bytes = |v: Vec<bf16>| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
                (to_bytes(down_bf16), None, None, None, to_bytes(up_bf16), None, None, None)
            },
            GatedResidualWeightsFormat::Int8H32 => {
                let down_w: Vec<u8> = (0..low_rank * stream_dim).map(|_| rng.random_range(1u8..=255)).collect();
                let down_s: Vec<bf16> = (0..stream_dim.div_ceil(64) * low_rank)
                    .map(|_| bf16::from_f32(rng.random_range(1e-4f32..5e-4)))
                    .collect();
                let down_in = random_signs(&mut rng, stream_dim);
                let down_out = random_signs(&mut rng, low_rank);

                let up_w: Vec<u8> = (0..stream_dim * low_rank).map(|_| rng.random_range(1u8..=255)).collect();
                let up_s: Vec<bf16> = (0..low_rank.div_ceil(64) * stream_dim)
                    .map(|_| bf16::from_f32(rng.random_range(5e-4f32..2e-3)))
                    .collect();
                let up_in = random_signs(&mut rng, low_rank);
                let up_out = random_signs(&mut rng, stream_dim);
                (down_w, Some(down_s), Some(down_in), Some(down_out), up_w, Some(up_s), Some(up_in), Some(up_out))
            },
        };

        let write_weights = has_write_gate.then(|| {
            (0..stream_count as usize * stream_dim).map(|_| bf16::from_f32(rng.random_range(-0.04f32..0.04))).collect()
        });
        let output_rht_signs = has_output_rht.then(|| random_signs(&mut rng, model_dim as usize));

        Self {
            model_dim,
            stream_count,
            low_rank_dim,
            batch_dim,
            format,
            has_write_gate,
            has_output_rht,
            stream,
            prev_write_gates,
            prev_update,
            norm_scales,
            down_weights,
            down_scales,
            down_input_signs,
            down_output_signs,
            up_weights,
            up_scales,
            up_input_signs,
            up_output_signs,
            write_weights,
            output_rht_signs,
        }
    }

    fn run<B: Backend>(&self) -> (Vec<bf16>, Vec<bf16>, Option<Vec<f32>>) {
        let context = create_context::<B>();
        let kernel = <<B as Backend>::Kernels as Kernels<B>>::GatedResidualReadKernel::new(
            &context,
            self.model_dim,
            self.stream_count,
            self.low_rank_dim,
            QWEN4_NORM_EPSILON,
            QWEN4_NORM_SCALE_OFFSET,
            self.has_write_gate,
            self.has_output_rht,
            self.format,
        )
        .expect("Failed to create GatedResidualReadKernel");

        let norm_scales = create_buffer_with_data::<B, f32>(&context, &self.norm_scales);
        let mut down_weights = create_buffer_with_data::<B, u8>(&context, &self.down_weights);
        let down_scales = self.down_scales.as_deref().map(|v| create_buffer_with_data::<B, bf16>(&context, v));
        let down_input_signs = self.down_input_signs.as_deref().map(|v| create_buffer_with_data::<B, u32>(&context, v));
        let down_output_signs =
            self.down_output_signs.as_deref().map(|v| create_buffer_with_data::<B, u32>(&context, v));
        let mut up_weights = create_buffer_with_data::<B, u8>(&context, &self.up_weights);
        let up_scales = self.up_scales.as_deref().map(|v| create_buffer_with_data::<B, bf16>(&context, v));
        let up_input_signs = self.up_input_signs.as_deref().map(|v| create_buffer_with_data::<B, u32>(&context, v));
        let up_output_signs = self.up_output_signs.as_deref().map(|v| create_buffer_with_data::<B, u32>(&context, v));
        let write_weights = self.write_weights.as_deref().map(|v| create_buffer_with_data::<B, bf16>(&context, v));
        let output_rht_signs = self.output_rht_signs.as_deref().map(|v| create_buffer_with_data::<B, u32>(&context, v));

        block_on(kernel.prepare_weights(&mut down_weights, &mut up_weights, &context))
            .expect("Failed to prepare GatedResidualRead weights");

        let weights = GatedResidualReadWeights {
            norm_scales: &norm_scales,
            down_weights: &down_weights,
            down_scales: down_scales.as_ref(),
            down_input_signs: down_input_signs.as_ref(),
            down_output_signs: down_output_signs.as_ref(),
            up_weights: &up_weights,
            up_scales: up_scales.as_ref(),
            up_input_signs: up_input_signs.as_ref(),
            up_output_signs: up_output_signs.as_ref(),
            write_weights: write_weights.as_ref(),
            output_rht_signs: output_rht_signs.as_ref(),
        };

        let mut stream_global = create_buffer_with_data::<B, bf16>(&context, &self.stream);
        let prev_gates_global =
            self.prev_write_gates.as_deref().map(|v| create_buffer_with_data::<B, f32>(&context, v));
        let prev_upd_global = self.prev_update.as_deref().map(|v| create_buffer_with_data::<B, bf16>(&context, v));
        let mut output_global = create_buffer::<B, bf16>(&context, (self.batch_dim * self.model_dim) as usize);
        let mut gates_global = self
            .has_write_gate
            .then(|| create_buffer::<B, f32>(&context, (self.batch_dim * self.stream_count) as usize));

        let mut cb = context.create_command_buffer(None, None).expect("Failed to create command buffer");
        let mut stream_scratch = cb
            .allocate_scratch_for_shape(&[self.batch_dim, self.stream_count, self.model_dim], DataType::BF16)
            .expect("allocate stream");
        cb.encode_copy(&stream_global, &mut stream_scratch);
        let mut output_scratch =
            cb.allocate_scratch_for_shape(&[self.batch_dim, self.model_dim], DataType::BF16).expect("allocate output");
        let mut gates_scratch = self
            .has_write_gate
            .then(|| cb.allocate_scratch_for_shape(&[self.batch_dim, self.stream_count], DataType::F32).unwrap());

        let pending = match (prev_gates_global.as_ref(), prev_upd_global.as_ref()) {
            (Some(write_gates), Some(update)) => Some(GatedResidualPendingWrite {
                write_gates,
                update,
            }),
            _ => None,
        };
        kernel
            .encode(
                &mut stream_scratch,
                pending,
                self.batch_dim,
                weights,
                &mut output_scratch,
                gates_scratch.as_mut(),
                &mut cb,
            )
            .expect("encode GatedResidualRead");
        cb.encode_copy(&stream_scratch, &mut stream_global);
        cb.encode_copy(&output_scratch, &mut output_global);
        if let (Some(src), Some(dst)) = (gates_scratch.as_ref(), gates_global.as_mut()) {
            cb.encode_copy(src, dst);
        }
        submit_command_buffer::<B, _>(cb);

        let updated_stream = buffer_to_vec::<B, bf16>(&context, &stream_global);
        let out = buffer_to_vec::<B, bf16>(&context, &output_global);
        let gates = gates_global.as_ref().map(|buf| buffer_to_vec::<B, f32>(&context, buf));
        (updated_stream, out, gates)
    }
}

#[uzu_test]
fn test_gated_residual_expand_bf16() {
    let batch_dim = 3u32;
    let model_dim = 64u32;
    let stream_count = 4u32;

    let input: Vec<bf16> =
        (0..(batch_dim * model_dim)).map(|i| bf16::from_f32(((i * 37) % 101) as f32 * 0.02 - 1.0)).collect();
    let expected: Vec<bf16> = input
        .chunks_exact(model_dim as usize)
        .flat_map(|row| std::iter::repeat_n(row, stream_count as usize).flatten().copied())
        .collect();

    for_each_backend!(|B| {
        let context = create_context::<B>();
        let kernel =
            <<B as Backend>::Kernels as Kernels<B>>::GatedResidualExpandKernel::new(&context, model_dim, stream_count)
                .expect("Failed to create GatedResidualExpandKernel");

        let input_buffer = create_buffer_with_data::<B, bf16>(&context, &input);
        let mut output_buffer = create_buffer::<B, bf16>(&context, expected.len());

        let mut command_buffer = context.create_command_buffer(None, None).expect("Failed to create command buffer");
        kernel.encode(&input_buffer, &mut output_buffer, batch_dim, &mut command_buffer);
        submit_command_buffer::<B, _>(command_buffer);

        let actual = buffer_to_vec::<B, bf16>(&context, &output_buffer);
        assert_eq_float(
            &expected,
            &actual,
            0.0,
            &format!("GatedResidualExpand failed on {}", std::any::type_name::<B>()),
        );
    });
}

#[uzu_test]
fn test_gated_residual_write_bf16() {
    let batch_dim = 3u32;
    let model_dim = 64u32;
    let stream_count = 4u32;

    let stream: Vec<bf16> = (0..(batch_dim * stream_count * model_dim))
        .map(|i| bf16::from_f32(((i * 19) % 83) as f32 * 0.03 - 1.2))
        .collect();
    let write_gates: Vec<f32> = (0..(batch_dim * stream_count)).map(|i| ((i * 29) % 41) as f32 * 0.05).collect();
    let update: Vec<bf16> =
        (0..(batch_dim * model_dim)).map(|i| bf16::from_f32(((i * 43) % 71) as f32 * 0.02 - 0.7)).collect();

    let mut expected = stream.clone();
    for row in 0..batch_dim as usize {
        for s in 0..stream_count as usize {
            let row_stream = row * stream_count as usize + s;
            let gate = write_gates[row_stream];
            for ch in 0..model_dim as usize {
                let idx = row_stream * model_dim as usize + ch;
                expected[idx] =
                    bf16::from_f32(stream[idx].to_f32() + gate * update[row * model_dim as usize + ch].to_f32());
            }
        }
    }

    for_each_backend!(|B| {
        let context = create_context::<B>();
        let kernel =
            <<B as Backend>::Kernels as Kernels<B>>::GatedResidualWriteKernel::new(&context, model_dim, stream_count)
                .expect("Failed to create GatedResidualWriteKernel");

        let mut stream_buffer = create_buffer_with_data::<B, bf16>(&context, &stream);
        let gates_buffer = create_buffer_with_data::<B, f32>(&context, &write_gates);
        let update_buffer = create_buffer_with_data::<B, bf16>(&context, &update);

        let mut command_buffer = context.create_command_buffer(None, None).expect("Failed to create command buffer");
        kernel.encode(&mut stream_buffer, &gates_buffer, &update_buffer, batch_dim, &mut command_buffer);
        submit_command_buffer::<B, _>(command_buffer);

        let actual = buffer_to_vec::<B, bf16>(&context, &stream_buffer);
        assert_eq_float(
            &expected,
            &actual,
            1e-2,
            &format!("GatedResidualWrite failed on {}", std::any::type_name::<B>()),
        );
    });
}

#[cfg(backend = "metal")]
#[uzu_test]
fn test_gated_residual_read_qwen4_proptest() {
    const MODEL_DIM: u32 = 2048;
    const STREAM_COUNT: u32 = 4;
    const LOW_RANK_DIM: u32 = 256;
    let strategy = (
        any::<u64>(),
        prop_oneof![1u32..=8, 9u32..=32, 33u32..=128],
        prop_oneof![Just(GatedResidualWeightsFormat::Bf16), Just(GatedResidualWeightsFormat::Int8H32)],
        any::<bool>(),
        any::<bool>(),
        any::<bool>(),
    );
    proptest!(ProptestConfig::with_cases(8), |(
        (seed, batch_dim, format, has_pending_write, has_write_gate, has_output_rht) in strategy
    )| {
        let case = ReadCaseData::random(
            seed,
            MODEL_DIM,
            STREAM_COUNT,
            LOW_RANK_DIM,
            batch_dim,
            format,
            has_pending_write,
            has_write_gate,
            has_output_rht,
        );
        let (expected_stream, expected_out, expected_gates) = case.run::<Cpu>();
        let (actual_stream, actual_out, actual_gates) = case.run::<Metal>();

        assert_eq_float(
            &expected_stream,
            &actual_stream,
            1e-2,
            &format!("stream mismatch batch={batch_dim} format={format:?} pending={has_pending_write}"),
        );
        let max_abs = expected_out.iter().map(|v| v.to_f32().abs()).fold(1.0f32, f32::max);
        assert_eq_float(
            &expected_out,
            &actual_out,
            0.02 * max_abs,
            &format!("output mismatch batch={batch_dim} format={format:?} pending={has_pending_write} rht={has_output_rht}"),
        );
        if let (Some(exp_g), Some(act_g)) = (expected_gates, actual_gates) {
            let g_abs = exp_g.iter().map(|v| v.abs()).fold(1.0f32, f32::max);
            assert_eq_float(
                &exp_g,
                &act_g,
                0.02 * g_abs,
                &format!("write_gates mismatch batch={batch_dim} format={format:?} pending={has_pending_write}"),
            );
        }
    });
}

#[cfg(backend = "metal")]
#[uzu_test]
fn test_gated_residual_read_batch_tiers_and_shapes() {
    let cases = [
        // Partial tiles, uneven stream splits, and the transition to staged execution above 32 rows.
        (0x201u64, 192u32, 1u32, 64u32, 1u32, GatedResidualWeightsFormat::Int8H32, false, false, false),
        (0x202u64, 1088u32, 3u32, 192u32, 7u32, GatedResidualWeightsFormat::Int8H32, true, true, false),
        (0x203u64, 2048u32, 4u32, 256u32, 8u32, GatedResidualWeightsFormat::Int8H32, true, true, true),
        // Partial eight-token tiles with and without a pending write.
        (0x209u64, 1024u32, 4u32, 64u32, 9u32, GatedResidualWeightsFormat::Int8H32, false, true, false),
        (0x20au64, 2048u32, 4u32, 256u32, 7u32, GatedResidualWeightsFormat::Int8H32, true, false, true),
        (0x204u64, 192u32, 5u32, 192u32, 9u32, GatedResidualWeightsFormat::Bf16, false, true, true),
        (0x205u64, 3072u32, 2u32, 192u32, 17u32, GatedResidualWeightsFormat::Int8H32, true, false, false),
        (0x206u64, 256u32, 8u32, 64u32, 31u32, GatedResidualWeightsFormat::Int8H32, false, true, true),
        (0x207u64, 64u32, 1u32, 256u32, 32u32, GatedResidualWeightsFormat::Bf16, true, true, false),
        (0x208u64, 256u32, 4u32, 128u32, 33u32, GatedResidualWeightsFormat::Int8H32, true, true, false),
        (0x101u64, 2048u32, 4u32, 256u32, 520u32, GatedResidualWeightsFormat::Int8H32, true, true, true),
        (0x102u64, 2048u32, 4u32, 256u32, 520u32, GatedResidualWeightsFormat::Bf16, false, false, false),
        (0x103u64, 256u32, 2u32, 128u32, 5u32, GatedResidualWeightsFormat::Int8H32, true, true, true),
        (0x104u64, 256u32, 6u32, 128u32, 12u32, GatedResidualWeightsFormat::Int8H32, true, true, false),
        (0x105u64, 256u32, 2u32, 128u32, 40u32, GatedResidualWeightsFormat::Bf16, true, true, true),
        (0x106u64, 2048u32, 4u32, 256u32, 16u32, GatedResidualWeightsFormat::Int8H32, true, true, true),
        (0x107u64, 2048u32, 4u32, 256u32, 12u32, GatedResidualWeightsFormat::Bf16, true, true, false),
        (0x108u64, 2048u32, 4u32, 256u32, 20u32, GatedResidualWeightsFormat::Bf16, true, true, true),
        (0x109u64, 2048u32, 4u32, 256u32, 700u32, GatedResidualWeightsFormat::Int8H32, true, true, true),
        (0x10au64, 2048u32, 4u32, 256u32, 1700u32, GatedResidualWeightsFormat::Int8H32, true, true, true),
    ];
    for (
        seed,
        model_dim,
        stream_count,
        low_rank_dim,
        batch_dim,
        format,
        has_pending_write,
        has_write_gate,
        has_output_rht,
    ) in cases
    {
        let case = ReadCaseData::random(
            seed,
            model_dim,
            stream_count,
            low_rank_dim,
            batch_dim,
            format,
            has_pending_write,
            has_write_gate,
            has_output_rht,
        );
        let (expected_stream, expected_out, expected_gates) = case.run::<Cpu>();
        let (actual_stream, actual_out, actual_gates) = case.run::<Metal>();

        assert_eq_float(
            &expected_stream,
            &actual_stream,
            1e-2,
            &format!(
                "stream mismatch dims=({model_dim},{stream_count},{low_rank_dim}) batch={batch_dim} format={format:?}"
            ),
        );
        let max_abs = expected_out.iter().map(|v| v.to_f32().abs()).fold(1.0f32, f32::max);
        assert_eq_float(
            &expected_out,
            &actual_out,
            0.02 * max_abs,
            &format!(
                "output mismatch dims=({model_dim},{stream_count},{low_rank_dim}) batch={batch_dim} format={format:?}"
            ),
        );
        if let (Some(exp_g), Some(act_g)) = (expected_gates, actual_gates) {
            let g_abs = exp_g.iter().map(|v| v.abs()).fold(1.0f32, f32::max);
            assert_eq_float(
                &exp_g,
                &act_g,
                0.02 * g_abs,
                &format!(
                    "write_gates mismatch dims=({model_dim},{stream_count},{low_rank_dim}) batch={batch_dim} format={format:?}"
                ),
            );
        }
    }
}
