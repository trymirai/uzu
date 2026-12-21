use std::fmt::{Debug, Display};

use futures::executor::block_on;
use half::bf16;
use num_traits::Float;
use uzu_engine_macros::uzu_test;

use crate::{
    backends::{
        common::{
            Backend, CommandBufferEncoding, CommandBufferExecutable, CommandBufferPending, Context,
            gpu_types::{activation_type::ActivationType, hadamard_order::HADAMARD_TRANSFORM_BLOCK_SIZE},
            kernel::{
                ActivationFormat, ActivationQuantization, GatedActMul, GatedActMulSettings, matmul::Int8CodeLayout,
            },
        },
        cpu::Cpu,
    },
    config::clipping::ClippingBounds,
    data_type::{DataType, DataTypeRepr},
    tests::{
        assert::assert_eq_float,
        helpers::{
            buffer_to_vec, create_buffer, create_buffer_with_data, create_sign_buffer, for_each_backend,
            for_each_non_cpu_backend,
        },
    },
};

struct InterleavedInput<T: DataTypeRepr + Float> {
    fused_up: Box<[T]>,
    hadamard_factors: Box<[i32]>,
    gated_dim: u32,
    batch_dim: u32,
    act_type: ActivationType,
}

fn interleaved_input<T: DataTypeRepr + Float>(act_type: ActivationType) -> InterleavedInput<T> {
    let gated_dim = 128u32;
    let batch_dim = 4u32;
    let fused_length = (batch_dim * 2 * gated_dim) as usize;
    let mut fused_up: Vec<T> = vec![T::zero(); fused_length];
    for index in 0..fused_length {
        fused_up[index] = T::from((index as f32 * 0.1).sin() * 2.0f32).unwrap();
    }
    InterleavedInput {
        fused_up: fused_up.into_boxed_slice(),
        hadamard_factors: vec![1; gated_dim as usize].into_boxed_slice(),
        gated_dim,
        batch_dim,
        act_type,
    }
}

fn run_interleaved<T: DataTypeRepr + Float, B: Backend>(
    input: &InterleavedInput<T>,
    use_hadamard: bool,
) -> Vec<T> {
    let context = block_on(B::Context::new()).expect("create context");
    let kernel = GatedActMul::<B>::full_precision(
        &context,
        T::data_type(),
        true,
        use_hadamard.then_some(HADAMARD_TRANSFORM_BLOCK_SIZE),
        input.act_type,
        GatedActMulSettings::default(),
    )
    .expect("create GatedActMul");

    let fused_length = (input.batch_dim * 2 * input.gated_dim) as usize;
    let output_length = (input.batch_dim * input.gated_dim) as usize;
    let fused_up = create_buffer_with_data::<B, T>(&context, &input.fused_up[..fused_length]);
    let hadamard_factors = create_sign_buffer::<B>(&context, &input.hadamard_factors);
    let mut output = create_buffer::<B, T>(&context, output_length);

    let mut command_buffer = context.create_command_buffer(None, None).expect("create command buffer");
    kernel.encode_fp(
        &fused_up,
        None::<&<B as Backend>::GlobalGpuBuffer>,
        &mut output,
        use_hadamard.then_some(&hadamard_factors),
        input.gated_dim,
        input.batch_dim,
        0,
        0,
        &mut command_buffer,
    );
    block_on(command_buffer.end_encoding().submit().wait_until_completed()).unwrap();

    buffer_to_vec::<B, T>(&context, &output)
}

fn interleaved_test<T: DataTypeRepr + Float + Debug + Display>(act_type: ActivationType) {
    let eps = if matches!(T::data_type(), DataType::BF16) {
        0.02f32
    } else {
        1e-5
    };
    let input = interleaved_input::<T>(act_type);
    let expected = run_interleaved::<T, Cpu>(&input, false);
    for_each_non_cpu_backend!(|B| {
        let output = run_interleaved::<T, B>(&input, false);
        let message = format!("interleaved mismatch for backend {}", std::any::type_name::<B>());
        assert_eq_float::<T>(&expected, &output, eps, &message);
    });
}

#[uzu_test]
#[ignore] // TODO: flaky
fn test_gated_act_mul_interleaved_hadamard_bf16() {
    let input = interleaved_input::<bf16>(ActivationType::SILU);
    let expected = run_interleaved::<bf16, Cpu>(&input, true);
    for_each_non_cpu_backend!(|B| {
        let actual = run_interleaved::<bf16, B>(&input, true);
        assert_eq_float::<bf16>(&expected, &actual, 0.02, "Hadamard gated activation mismatch");
    });
}

#[uzu_test]
fn test_gated_act_mul_interleaved_silu_f32() {
    interleaved_test::<f32>(ActivationType::SILU);
}

#[uzu_test]
fn test_gated_act_mul_interleaved_silu_bf16() {
    interleaved_test::<bf16>(ActivationType::SILU);
}

fn run_nibble_grouped_quantized<B: Backend>(
    input: &InterleavedInput<bf16>,
    hadamard_size: u32,
) -> (Vec<i8>, Vec<f32>) {
    let context = block_on(B::Context::new()).expect("create context");
    let act_operand = create_buffer_with_data::<B, bf16>(&context, &input.fused_up);
    let factors = create_sign_buffer::<B>(&context, &input.hadamard_factors);
    let mut values = create_buffer::<B, i8>(&context, (input.batch_dim * input.gated_dim) as usize);
    let mut scales = create_buffer::<B, f32>(&context, (input.batch_dim * input.gated_dim / 128) as usize);
    let kernel = GatedActMul::<B>::quantized(
        &context,
        DataType::BF16,
        hadamard_size,
        ActivationFormat::Int8(
            ActivationQuantization::new(128, 128, false, Int8CodeLayout::GroupedByNibble)
                .expect("supported activation quantization"),
        ),
        input.act_type,
        GatedActMulSettings::default(),
    )
    .expect("create quantized GatedActMul");
    let mut command_buffer = context.create_command_buffer(None, None).expect("create command buffer");
    kernel.encode_quantized(
        &act_operand,
        &mut values,
        &mut scales,
        None::<&mut B::GlobalGpuBuffer>,
        &factors,
        input.gated_dim,
        input.batch_dim,
        &mut command_buffer,
    );
    block_on(command_buffer.end_encoding().submit().wait_until_completed()).unwrap();
    (buffer_to_vec(&*context, &values), buffer_to_vec(&*context, &scales))
}

fn nibble_grouped_quantization_matches_cpu(hadamard_size: u32) {
    let input = interleaved_input::<bf16>(ActivationType::SILU);
    let (expected_values, expected_scales) = run_nibble_grouped_quantized::<Cpu>(&input, hadamard_size);
    for_each_non_cpu_backend!(|B| {
        let (actual_values, actual_scales) = run_nibble_grouped_quantized::<B>(&input, hadamard_size);
        let group_size = input.gated_dim as usize;
        // Boundary rounding can shift one code; normalize dequantized error by group peak.
        for (index, (&actual, &expected)) in actual_values.iter().zip(&expected_values).enumerate() {
            let group = index / group_size;
            let (actual_scale, expected_scale) = (actual_scales[group], expected_scales[group]);
            if index % group_size == 0 {
                let scale_error = (actual_scale - expected_scale).abs() / expected_scale;
                assert!(scale_error < 1e-3, "scale {group}: {actual_scale} != {expected_scale}");
            }
            let actual = actual as f32 * actual_scale;
            let expected = expected as f32 * expected_scale;
            let error = (actual - expected).abs() / (127.0 * actual_scale.max(expected_scale));
            assert!(error <= 1e-2, "gated activation value {index}: {actual} != {expected} (error {error})");
        }
    });
}

#[uzu_test]
fn test_gated_act_mul_nibble_grouped_quantization_matches_cpu() {
    for hadamard_size in [HADAMARD_TRANSFORM_BLOCK_SIZE, 128] {
        nibble_grouped_quantization_matches_cpu(hadamard_size);
    }
}

#[uzu_test]
fn test_gated_act_mul_interleaved_gelu_f32() {
    interleaved_test::<f32>(ActivationType::GELUApprox);
}

#[uzu_test]
fn test_gated_act_mul_interleaved_gelu_bf16() {
    interleaved_test::<bf16>(ActivationType::GELUApprox);
}

#[uzu_test]
fn test_gated_act_mul_interleaved_gelu_exact_f32() {
    interleaved_test::<f32>(ActivationType::GELUExact);
}

struct SeparateInput<T: DataTypeRepr + Float> {
    gate_out: Box<[T]>,
    per_layer_input: Box<[T]>,
    gated_dim: u32,
    batch_dim: u32,
    value_offset: u32,
    value_row_stride: u32,
    act_type: ActivationType,
}

fn separate_input<T: DataTypeRepr + Float>() -> (SeparateInput<T>, Vec<T>) {
    let gate_out = [1.0_f32, 2.0, 3.0, 4.0].into_iter().map(|value| T::from(value).unwrap()).collect::<Vec<_>>();
    let per_layer_input = [0.0_f32, 0.0, 10.0, 20.0, 30.0, 40.0, 0.0, 0.0, 50.0, 60.0, 70.0, 80.0]
        .into_iter()
        .map(|value| T::from(value).unwrap())
        .collect::<Vec<_>>();
    let expected = [10.0_f32, 40.0, 150.0, 240.0].into_iter().map(|value| T::from(value).unwrap()).collect::<Vec<_>>();

    // ple_dim=2, batch=2, num_layers=3, layer_index=1 -> value_offset=2, value_row_stride=6
    (
        SeparateInput {
            gate_out: gate_out.into_boxed_slice(),
            per_layer_input: per_layer_input.into_boxed_slice(),
            gated_dim: 2,
            batch_dim: 2,
            value_offset: 2,
            value_row_stride: 6,
            act_type: ActivationType::IDENTITY,
        },
        expected,
    )
}

fn run_separate<T: DataTypeRepr + Float, B: Backend>(input: &SeparateInput<T>) -> Vec<T> {
    let context = block_on(B::Context::new()).expect("create context");
    let kernel = GatedActMul::<B>::full_precision(
        &context,
        T::data_type(),
        false,
        None,
        input.act_type,
        GatedActMulSettings::default(),
    )
    .expect("create GatedActMul");

    let gate_out = create_buffer_with_data::<B, T>(&context, &input.gate_out);
    let per_layer_input = create_buffer_with_data::<B, T>(&context, &input.per_layer_input);
    let mut output = create_buffer::<B, T>(&context, (input.batch_dim * input.gated_dim) as usize);

    let mut command_buffer = context.create_command_buffer(None, None).expect("create command buffer");
    kernel.encode_fp(
        &gate_out,
        Some(&per_layer_input),
        &mut output,
        None::<&B::GlobalGpuBuffer>,
        input.gated_dim,
        input.batch_dim,
        input.value_offset,
        input.value_row_stride,
        &mut command_buffer,
    );
    block_on(command_buffer.end_encoding().submit().wait_until_completed()).unwrap();

    buffer_to_vec::<B, T>(&context, &output)
}

fn separate_test<T: DataTypeRepr + Float + Debug>() {
    let (input, expected) = separate_input::<T>();
    for_each_backend!(|B| {
        let output = run_separate::<T, B>(&input);
        assert_eq!(expected, output, "separate mismatch for backend {}", std::any::type_name::<B>());
    });
}

#[uzu_test]
fn test_gated_act_mul_separate_f32() {
    separate_test::<f32>();
}

#[uzu_test]
fn test_gated_act_mul_separate_bf16() {
    separate_test::<bf16>();
}

fn transformed_interleaved_test<T: DataTypeRepr + Float + Debug + Display>(
    gate_clipping: ClippingBounds,
    value_clipping: ClippingBounds,
) {
    const GATED_DIM: u32 = 4;
    const ACTIVATION_ALPHA: f32 = 0.5;

    let values = [-4.0f32, -1.0, 2.0, 5.0];
    let gates = [-3.0f32, -0.5, 1.0, 4.0];
    let (gate_clip_min, gate_clip_max) = gate_clipping.into_pair().unwrap_or((f32::MIN, f32::MAX));
    let (value_clip_min, value_clip_max) = value_clipping.into_pair().unwrap_or((f32::MIN, f32::MAX));
    let fused_up = values.into_iter().chain(gates).map(|value| T::from(value).unwrap()).collect::<Vec<_>>();
    let expected = values
        .into_iter()
        .zip(gates)
        .map(|(value, gate)| {
            let value = T::from(value.clamp(value_clip_min, value_clip_max)).unwrap();
            let gate = gate.clamp(gate_clip_min, gate_clip_max);
            let activated = T::from(gate / (1.0 + (-ACTIVATION_ALPHA * gate).exp())).unwrap();
            value * activated
        })
        .collect::<Vec<_>>();
    let tolerance = if T::data_type() == DataType::BF16 {
        0.02
    } else {
        1e-5
    };
    let settings = GatedActMulSettings {
        activation_alpha: Some(ACTIVATION_ALPHA),
        gate_clipping,
        value_clipping,
    };

    for_each_backend!(|B| {
        let context = block_on(<B as Backend>::Context::new()).expect("create context");
        let kernel =
            GatedActMul::<B>::full_precision(&context, T::data_type(), true, None, ActivationType::SILU, settings)
                .expect("create transformed GatedActMul");
        let fused_up = create_buffer_with_data::<B, T>(&context, &fused_up);
        let mut output = create_buffer::<B, T>(&context, GATED_DIM as usize);
        let mut command_buffer = context.create_command_buffer(None, None).expect("create command buffer");
        kernel.encode_fp(
            &fused_up,
            None::<&<B as Backend>::GlobalGpuBuffer>,
            &mut output,
            None::<&<B as Backend>::GlobalGpuBuffer>,
            GATED_DIM,
            1,
            0,
            0,
            &mut command_buffer,
        );
        block_on(command_buffer.end_encoding().submit().wait_until_completed()).unwrap();

        let output = buffer_to_vec::<B, T>(&context, &output);
        assert_eq_float(
            &expected,
            &output,
            tolerance,
            &format!("transformed mismatch for backend {}", <B as Backend>::NAME),
        );
    });
}

#[uzu_test]
fn test_gated_act_mul_transforms_f32() {
    transformed_interleaved_test::<f32>(
        serde_json::from_str("[-1.0,2.0]").unwrap(),
        serde_json::from_str("[-2.0,3.0]").unwrap(),
    );
}

#[uzu_test]
fn test_gated_act_mul_transforms_bf16() {
    transformed_interleaved_test::<bf16>(
        serde_json::from_str("[-1.0,2.0]").unwrap(),
        serde_json::from_str("[-2.0,3.0]").unwrap(),
    );
}

#[uzu_test]
fn test_gated_act_mul_one_sided_clipping_f32() {
    transformed_interleaved_test::<f32>(
        serde_json::from_str("[-1.0,null]").unwrap(),
        serde_json::from_str("[null,3.0]").unwrap(),
    );
}

#[uzu_test]
fn test_gated_act_mul_one_sided_clipping_bf16() {
    transformed_interleaved_test::<bf16>(
        serde_json::from_str("[-1.0,null]").unwrap(),
        serde_json::from_str("[null,3.0]").unwrap(),
    );
}

#[uzu_test]
fn test_gated_act_mul_clipping_bounds_wire_format() {
    let cases = [
        ("null", None),
        ("[-1.0,2.0]", Some((-1.0, 2.0))),
        ("[-1.0,null]", Some((-1.0, f32::MAX))),
        ("[null,3.0]", Some((f32::MIN, 3.0))),
    ];

    for (json, expected) in cases {
        let bounds = serde_json::from_str::<ClippingBounds>(json).expect("deserialize clipping bounds");
        assert_eq!(bounds.into_pair(), expected);
        assert_eq!(serde_json::to_string(&bounds).expect("serialize clipping bounds"), json);
    }

    let empty_pair = serde_json::from_str::<ClippingBounds>("[null,null]").expect("deserialize empty bounds");
    assert_eq!(empty_pair.into_pair(), None);
    assert_eq!(serde_json::to_string(&empty_pair).expect("serialize empty bounds"), "null");
}
