use std::fmt::{Debug, Display};

use futures::executor::block_on;
use half::{bf16, f16};
use num_traits::Float;
use uzu_engine_macros::uzu_test;

use crate::{
    backends::{
        common::{
            Backend, CommandBufferEncoding, CommandBufferExecutable, CommandBufferPending, Context, Kernels,
            kernel::TensorAddScaleKernel,
        },
        cpu::Cpu,
    },
    data_type::{DataType, DataTypeRepr},
    tests::{
        assert::assert_eq_float,
        helpers::{buffer_to_vec, create_buffer, create_buffer_with_data, for_each_non_cpu_backend},
    },
};

struct Input<T: DataTypeRepr + Float> {
    input: Box<[T]>,
    bias: Box<[T]>,
    num_cols: u32,
    length: u32,
    scale: f32,
}

fn get_input<T: DataTypeRepr + Float>(
    num_rows: usize,
    num_cols: usize,
) -> (Vec<T>, Vec<T>) {
    let length = num_rows * num_cols;
    let input: Vec<T> = (0..length).map(|i| T::from((i as f32 * 0.3) - 5.0).unwrap()).collect();
    let bias: Vec<T> = (0..num_cols).map(|i| T::from((i as f32 * 0.7) - 2.0).unwrap()).collect();
    (input, bias)
}

fn get_output<T: DataTypeRepr + Float, B: Backend>(
    input: &Input<T>,
    in_place: bool,
    has_bias: bool,
) -> Vec<T> {
    let context = block_on(B::Context::new()).expect("Failed to create Context");

    let kernel = <<B as Backend>::Kernels as Kernels<B>>::TensorAddScaleKernel::new(
        &context,
        T::data_type(),
        in_place,
        has_bias,
    )
    .expect("Failed to create TensorAddScaleKernel");

    let length = input.length as usize;
    let num_cols = input.num_cols as usize;
    let input_buffer = (!in_place).then(|| create_buffer_with_data::<B, T>(&context, &input.input[..length]));
    let bias_buffer = has_bias.then(|| create_buffer_with_data::<B, T>(&context, &input.bias[..num_cols]));
    let mut output_buffer = match in_place {
        true => create_buffer_with_data::<B, T>(&context, &input.input[..length]),
        false => create_buffer::<B, T>(&context, length),
    };

    let mut command_buffer = context.create_command_buffer(None, None).expect("Failed to create command buffer");
    kernel.encode(
        input_buffer.as_ref(),
        bias_buffer.as_ref(),
        &mut output_buffer,
        input.num_cols,
        input.length,
        input.scale,
        &mut command_buffer,
    );
    block_on(command_buffer.end_encoding().submit().wait_until_completed()).unwrap();

    buffer_to_vec::<B, T>(&context, &output_buffer)
}

fn get_test_data_basic<T: DataTypeRepr + Float>() -> (Input<T>, Vec<T>) {
    let num_rows = 4usize;
    let num_cols = 32usize;
    let (data, bias) = get_input::<T>(num_rows, num_cols);

    let input = Input {
        input: data.into_boxed_slice(),
        bias: bias.into_boxed_slice(),
        num_cols: num_cols as u32,
        length: (num_rows * num_cols) as u32,
        scale: 0.5,
    };

    let expected = get_output::<T, Cpu>(&input, false, true);
    (input, expected)
}

fn get_test_data_large<T: DataTypeRepr + Float>() -> (Input<T>, Vec<T>) {
    let num_rows = 64usize;
    let num_cols = 128usize;
    let (data, bias) = get_input::<T>(num_rows, num_cols);

    let input = Input {
        input: data.into_boxed_slice(),
        bias: bias.into_boxed_slice(),
        num_cols: num_cols as u32,
        length: (num_rows * num_cols) as u32,
        scale: 2.0,
    };

    let expected = get_output::<T, Cpu>(&input, false, true);
    (input, expected)
}

fn get_test_data_edge<T: DataTypeRepr + Float>() -> (Input<T>, Vec<T>) {
    // Single row, small dim, scale = 1.0
    let num_rows = 1usize;
    let num_cols = 4usize;
    let data: Vec<T> = [1.0f32, -1.0, 0.0, 3.5].iter().map(|&v| T::from(v).unwrap()).collect();
    let bias: Vec<T> = [0.5f32, -0.5, 1.0, 0.0].iter().map(|&v| T::from(v).unwrap()).collect();

    let input = Input {
        input: data.into_boxed_slice(),
        bias: bias.into_boxed_slice(),
        num_cols: num_cols as u32,
        length: (num_rows * num_cols) as u32,
        scale: 1.0,
    };

    let expected = get_output::<T, Cpu>(&input, false, true);
    (input, expected)
}

fn test_basic<T: DataTypeRepr + Float + Debug + Display>() {
    let eps = if matches!(T::data_type(), DataType::F16 | DataType::BF16) {
        0.05f32
    } else {
        1e-5
    };
    let (input, expected) = get_test_data_basic::<T>();
    for_each_non_cpu_backend!(|B| {
        let output = get_output::<T, B>(&input, false, true);
        assert_eq_float::<T>(
            &expected,
            &output,
            eps,
            &format!("TensorAddScale basic test failed for backend {}", std::any::type_name::<B>()),
        );
    });
}

fn test_large<T: DataTypeRepr + Float + Debug + Display>() {
    let eps = if matches!(T::data_type(), DataType::F16 | DataType::BF16) {
        0.05f32
    } else {
        1e-5
    };
    let (input, expected) = get_test_data_large::<T>();
    for_each_non_cpu_backend!(|B| {
        let output = get_output::<T, B>(&input, false, true);
        assert_eq_float::<T>(
            &expected,
            &output,
            eps,
            &format!("TensorAddScale large test failed for backend {}", std::any::type_name::<B>()),
        );
    });
}

fn test_edge<T: DataTypeRepr + Float + Debug + Display>() {
    let eps = if matches!(T::data_type(), DataType::F16 | DataType::BF16) {
        0.05f32
    } else {
        1e-5
    };
    let (input, expected) = get_test_data_edge::<T>();
    for_each_non_cpu_backend!(|B| {
        let output = get_output::<T, B>(&input, false, true);
        assert_eq_float::<T>(
            &expected,
            &output,
            eps,
            &format!("TensorAddScale edge test failed for backend {}", std::any::type_name::<B>()),
        );
    });
}

fn test_in_place<T: DataTypeRepr + Float + Debug + Display>() {
    let eps = if matches!(T::data_type(), DataType::F16 | DataType::BF16) {
        0.05f32
    } else {
        1e-5
    };
    let (input, expected) = get_test_data_basic::<T>();
    for_each_non_cpu_backend!(|B| {
        let output = get_output::<T, B>(&input, true, true);
        assert_eq_float::<T>(
            &expected,
            &output,
            eps,
            &format!("TensorAddScale in-place test failed for backend {}", std::any::type_name::<B>()),
        );
    });
}

fn test_no_bias<T: DataTypeRepr + Float + Debug + Display>() {
    let eps = if matches!(T::data_type(), DataType::F16 | DataType::BF16) {
        0.05f32
    } else {
        1e-5
    };
    let (input, _) = get_test_data_basic::<T>();
    let expected: Vec<T> =
        input.input.iter().map(|&value| T::from(value.to_f32().unwrap() * input.scale).unwrap()).collect();
    assert_eq_float::<T>(
        &expected,
        &get_output::<T, Cpu>(&input, true, false),
        eps,
        "TensorAddScale no-bias test failed for CPU",
    );
    for_each_non_cpu_backend!(|B| {
        let output = get_output::<T, B>(&input, true, false);
        assert_eq_float::<T>(
            &expected,
            &output,
            eps,
            &format!("TensorAddScale no-bias test failed for backend {}", std::any::type_name::<B>()),
        );
    });
}

// basic tests
#[uzu_test]
fn test_basic_f32() {
    test_basic::<f32>();
}

#[uzu_test]
fn test_basic_f16() {
    test_basic::<f16>();
}

#[uzu_test]
fn test_basic_bf16() {
    test_basic::<bf16>();
}

// large tests
#[uzu_test]
fn test_large_f32() {
    test_large::<f32>();
}

#[uzu_test]
fn test_large_f16() {
    test_large::<f16>();
}

#[uzu_test]
fn test_large_bf16() {
    test_large::<bf16>();
}

// edge tests
#[uzu_test]
fn test_edge_f32() {
    test_edge::<f32>();
}

#[uzu_test]
fn test_edge_f16() {
    test_edge::<f16>();
}

#[uzu_test]
fn test_edge_bf16() {
    test_edge::<bf16>();
}

#[uzu_test]
fn test_in_place_f32() {
    test_in_place::<f32>();
}

#[uzu_test]
fn test_in_place_f16() {
    test_in_place::<f16>();
}

#[uzu_test]
fn test_in_place_bf16() {
    test_in_place::<bf16>();
}

#[uzu_test]
fn test_no_bias_f32() {
    test_no_bias::<f32>();
}

#[uzu_test]
fn test_no_bias_f16() {
    test_no_bias::<f16>();
}

#[uzu_test]
fn test_no_bias_bf16() {
    test_no_bias::<bf16>();
}
