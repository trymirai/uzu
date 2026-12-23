use std::fmt::{Debug, Display};

use futures::executor::block_on;
use half::{bf16, f16};
use num_traits::Float;
use uzu_engine_macros::uzu_test;

use crate::{
    backends::{
        common::{
            Backend, CommandBufferEncoding, CommandBufferExecutable, CommandBufferPending, Context, Kernels,
            gpu_types::trie::TrieNode, kernel::ShortConvTrieKernel,
        },
        cpu::Cpu,
    },
    data_type::{DataType, DataTypeRepr},
    tests::{
        assert::assert_eq_float,
        helpers::{
            buffer_prefix_to_vec, buffer_to_vec, create_buffer, create_buffer_with_data, for_each_non_cpu_backend,
        },
    },
};

struct Input<T: DataTypeRepr + Float> {
    in_proj: Box<[T]>,
    w: Box<[f32]>,
    b: Option<Box<[f32]>>,
    base_state: Box<[T]>,
    parents: Box<[i32]>,
    suffix_len: u32,
    kernel_size: u32,
    in_proj_stride: u32,
    state_stride: u32,
    model_dim: u32,
}

fn get_output<T: DataTypeRepr + Float, B: Backend>(input: &Input<T>) -> (Vec<T>, Vec<T>) {
    let context = block_on(B::Context::new()).expect("Failed to create Context");

    let has_bias = input.b.is_some();
    let kernel = <<B as Backend>::Kernels as Kernels<B>>::ShortConvTrieKernel::new(
        &context,
        T::data_type(),
        DataType::F32,
        has_bias,
    )
    .expect("Failed to create ShortConvTrieKernel");

    let in_proj = create_buffer_with_data::<B, T>(&context, &input.in_proj);
    let w = create_buffer_with_data::<B, f32>(&context, &input.w);
    let b = input.b.as_ref().map(|b| create_buffer_with_data::<B, f32>(&context, b));

    let out_size = input.suffix_len as usize * input.model_dim as usize;
    let mut out = create_buffer::<B, T>(&context, out_size);

    let state_stride = input.state_stride as usize;
    let model_dim = input.model_dim as usize;
    let suffix_len = input.suffix_len as usize;

    let base_state_size = model_dim * state_stride;
    let base_state_buffer_size = base_state_size.max(1);
    let base_state_data: Vec<T> =
        input.base_state.iter().copied().chain(std::iter::repeat(T::zero())).take(base_state_buffer_size).collect();
    let base_state = create_buffer_with_data::<B, T>(&context, &base_state_data);

    let trie: Vec<TrieNode> = input
        .parents
        .iter()
        .enumerate()
        .map(|(node, &parent)| TrieNode {
            trie_start: node as u32,
            trie_end: node as u32,
            height: 0,
            parent,
            acceptance_probability: 1.0,
        })
        .collect();
    let trie = create_buffer_with_data::<B, u32>(&context, bytemuck::cast_slice(&trie));

    let suffix_state_size = suffix_len * model_dim * state_stride;
    let mut suffix_state = create_buffer::<B, T>(&context, suffix_state_size.max(1));

    let mut command_buffer = context.create_command_buffer(None, None).expect("Failed to create command buffer");
    kernel.encode(
        &in_proj,
        &w,
        b.as_ref(),
        &base_state,
        &trie,
        &mut out,
        &mut suffix_state,
        input.suffix_len,
        input.kernel_size,
        input.in_proj_stride,
        input.state_stride,
        input.model_dim,
        &mut command_buffer,
    );
    block_on(command_buffer.end_encoding().submit().wait_until_completed()).unwrap();

    (buffer_to_vec(&*context, &out), buffer_prefix_to_vec(&*context, &suffix_state, suffix_state_size))
}

/// Linear chain: node 0 has parent -1 (root), node i has parent i-1.
fn get_test_data_basic<T: DataTypeRepr + Float>(
    model_dim: usize,
    kernel_size: usize,
    suffix_len: usize,
    has_bias: bool,
) -> (Input<T>, Vec<T>, Vec<T>) {
    let state_stride = kernel_size.saturating_sub(1);
    let in_proj_stride = model_dim * 3;

    let mut in_proj = vec![T::zero(); suffix_len * in_proj_stride];
    for node in 0..suffix_len {
        for ch in 0..model_dim {
            let pre_gate = 0.3 * (ch as f32) + 1.0 + 0.05 * (node as f32);
            let post_gate = 0.01 * (ch as f32) + 1.0 + 0.02 * (node as f32);
            let x_in = 0.05 * (ch as f32) + 0.7 + 0.03 * (node as f32);
            in_proj[node * in_proj_stride + ch] = T::from(pre_gate).unwrap();
            in_proj[node * in_proj_stride + model_dim + ch] = T::from(post_gate).unwrap();
            in_proj[node * in_proj_stride + 2 * model_dim + ch] = T::from(x_in).unwrap();
        }
    }

    let mut w = vec![0.0f32; model_dim * kernel_size];
    for ch in 0..model_dim {
        for tap in 0..kernel_size {
            let val = 0.1 * (tap as f32) - 0.01 * (ch as f32) + 0.5;
            w[ch * kernel_size + tap] = val;
        }
    }

    let mut base_state = vec![T::zero(); model_dim * state_stride];
    for ch in 0..model_dim {
        for tap in 0..state_stride {
            let val = 0.1 * (ch as f32) + 0.01 * (tap as f32) + 0.5;
            base_state[ch * state_stride + tap] = T::from(val).unwrap();
        }
    }

    // Linear chain: 0 -> 1 -> 2 -> ...
    let mut parents = vec![0i32; suffix_len];
    parents[0] = -1;
    for i in 1..suffix_len {
        parents[i] = (i - 1) as i32;
    }

    let b = if has_bias {
        let mut bias = vec![0.0f32; model_dim];
        for ch in 0..model_dim {
            bias[ch] = 0.01 * (ch as f32) + 0.1;
        }
        Some(bias.into_boxed_slice())
    } else {
        None
    };

    let input = Input {
        in_proj: in_proj.into_boxed_slice(),
        w: w.into_boxed_slice(),
        b,
        base_state: base_state.into_boxed_slice(),
        parents: parents.into_boxed_slice(),
        suffix_len: suffix_len as u32,
        kernel_size: kernel_size as u32,
        in_proj_stride: in_proj_stride as u32,
        state_stride: state_stride as u32,
        model_dim: model_dim as u32,
    };

    let (out, suffix_state) = get_output::<T, Cpu>(&input);
    (input, out, suffix_state)
}

/// Branching trie: node 0 is root child (-1), nodes 1 and 2 both parent from 0.
fn get_test_data_branching<T: DataTypeRepr + Float>(
    model_dim: usize,
    kernel_size: usize,
    has_bias: bool,
) -> (Input<T>, Vec<T>, Vec<T>) {
    let suffix_len = 3;
    let state_stride = kernel_size.saturating_sub(1);
    let in_proj_stride = model_dim * 3;

    let mut in_proj = vec![T::zero(); suffix_len * in_proj_stride];
    for node in 0..suffix_len {
        for ch in 0..model_dim {
            let pre_gate = 0.2 * (ch as f32) + 0.8 + 0.1 * (node as f32);
            let post_gate = 0.02 * (ch as f32) + 0.9 + 0.05 * (node as f32);
            let x_in = 0.04 * (ch as f32) + 0.5 + 0.06 * (node as f32);
            in_proj[node * in_proj_stride + ch] = T::from(pre_gate).unwrap();
            in_proj[node * in_proj_stride + model_dim + ch] = T::from(post_gate).unwrap();
            in_proj[node * in_proj_stride + 2 * model_dim + ch] = T::from(x_in).unwrap();
        }
    }

    let mut w = vec![0.0f32; model_dim * kernel_size];
    for ch in 0..model_dim {
        for tap in 0..kernel_size {
            let val = 0.15 * (tap as f32) - 0.02 * (ch as f32) + 0.4;
            w[ch * kernel_size + tap] = val;
        }
    }

    let mut base_state = vec![T::zero(); model_dim * state_stride];
    for ch in 0..model_dim {
        for tap in 0..state_stride {
            let val = 0.08 * (ch as f32) + 0.02 * (tap as f32) + 0.3;
            base_state[ch * state_stride + tap] = T::from(val).unwrap();
        }
    }

    // Branching: node 0 -> root, nodes 1 & 2 -> node 0
    let parents = vec![-1i32, 0, 0];

    let b = if has_bias {
        let mut bias = vec![0.0f32; model_dim];
        for ch in 0..model_dim {
            bias[ch] = 0.02 * (ch as f32) + 0.05;
        }
        Some(bias.into_boxed_slice())
    } else {
        None
    };

    let input = Input {
        in_proj: in_proj.into_boxed_slice(),
        w: w.into_boxed_slice(),
        b,
        base_state: base_state.into_boxed_slice(),
        parents: parents.into_boxed_slice(),
        suffix_len: suffix_len as u32,
        kernel_size: kernel_size as u32,
        in_proj_stride: in_proj_stride as u32,
        state_stride: state_stride as u32,
        model_dim: model_dim as u32,
    };

    let (out, suffix_state) = get_output::<T, Cpu>(&input);
    (input, out, suffix_state)
}

/// Edge case: single node with parent -1.
fn get_test_data_edge<T: DataTypeRepr + Float>(
    model_dim: usize,
    kernel_size: usize,
    has_bias: bool,
) -> (Input<T>, Vec<T>, Vec<T>) {
    let state_stride = kernel_size.saturating_sub(1);
    let in_proj_stride = model_dim * 3;
    let suffix_len = 1;

    let mut in_proj = vec![T::zero(); suffix_len * in_proj_stride];
    for ch in 0..model_dim {
        let pre_gate = 0.5 + 0.1 * (ch as f32);
        let post_gate = 0.5 + 0.1 * (ch as f32);
        let x_in = 1e-3 * (ch as f32) + 0.01;
        in_proj[ch] = T::from(pre_gate).unwrap();
        in_proj[model_dim + ch] = T::from(post_gate).unwrap();
        in_proj[2 * model_dim + ch] = T::from(x_in).unwrap();
    }

    let mut w = vec![0.0f32; model_dim * kernel_size];
    for ch in 0..model_dim {
        for tap in 0..kernel_size {
            let val = 0.25 * (tap as f32) + 0.1;
            w[ch * kernel_size + tap] = val;
        }
    }

    let mut base_state = vec![T::zero(); model_dim * state_stride];
    for ch in 0..model_dim {
        for tap in 0..state_stride {
            let val = 1e-3 * (ch as f32) + 1e-3 * (tap as f32) + 0.01;
            base_state[ch * state_stride + tap] = T::from(val).unwrap();
        }
    }

    let parents = vec![-1i32];

    let b = if has_bias {
        let mut bias = vec![0.0f32; model_dim];
        for ch in 0..model_dim {
            bias[ch] = 0.005 * (ch as f32) + 0.01;
        }
        Some(bias.into_boxed_slice())
    } else {
        None
    };

    let input = Input {
        in_proj: in_proj.into_boxed_slice(),
        w: w.into_boxed_slice(),
        b,
        base_state: base_state.into_boxed_slice(),
        parents: parents.into_boxed_slice(),
        suffix_len: suffix_len as u32,
        kernel_size: kernel_size as u32,
        in_proj_stride: in_proj_stride as u32,
        state_stride: state_stride as u32,
        model_dim: model_dim as u32,
    };

    let (out, suffix_state) = get_output::<T, Cpu>(&input);
    (input, out, suffix_state)
}

fn test_internal<T: DataTypeRepr + Float + Debug + Display>(
    input: &Input<T>,
    expected_out: &[T],
    expected_state: &[T],
) {
    let eps = if matches!(T::data_type(), DataType::F16 | DataType::BF16) {
        0.02f32
    } else {
        5e-3
    };

    for_each_non_cpu_backend!(|B| {
        let (out, suffix_state) = get_output::<T, B>(input);
        let msg = format!(
            "ShortConvTrie out failed with backend={}, has_bias={}, kernel_size={}, model_dim={}, suffix_len={}",
            std::any::type_name::<B>(),
            input.b.is_some(),
            input.kernel_size,
            input.model_dim,
            input.suffix_len,
        );
        assert_eq_float::<T>(expected_out, &out, eps, &msg);

        let state_msg = format!(
            "ShortConvTrie state failed with backend={}, has_bias={}, kernel_size={}, model_dim={}, suffix_len={}",
            std::any::type_name::<B>(),
            input.b.is_some(),
            input.kernel_size,
            input.model_dim,
            input.suffix_len,
        );
        assert_eq_float::<T>(expected_state, &suffix_state, eps, &state_msg);
    });
}

fn test_basic<T: DataTypeRepr + Float + Debug + Display>() {
    for has_bias in [false, true] {
        let (input, expected_out, expected_state) = get_test_data_basic::<T>(64, 4, 3, has_bias);
        test_internal(&input, &expected_out, &expected_state);
    }
}

fn test_large<T: DataTypeRepr + Float + Debug + Display>() {
    for has_bias in [false, true] {
        let (input, expected_out, expected_state) = get_test_data_basic::<T>(256, 4, 3, has_bias);
        test_internal(&input, &expected_out, &expected_state);
    }
}

fn test_branching<T: DataTypeRepr + Float + Debug + Display>() {
    for has_bias in [false, true] {
        let (input, expected_out, expected_state) = get_test_data_branching::<T>(64, 4, has_bias);
        test_internal(&input, &expected_out, &expected_state);
    }
}

fn test_edge_small<T: DataTypeRepr + Float + Debug + Display>() {
    for has_bias in [false, true] {
        let (input, expected_out, expected_state) = get_test_data_edge::<T>(4, 2, has_bias);
        test_internal(&input, &expected_out, &expected_state);
    }
}

fn test_edge_kernel<T: DataTypeRepr + Float + Debug + Display>() {
    for has_bias in [false, true] {
        let (input, expected_out, expected_state) = get_test_data_edge::<T>(4, 1, has_bias);
        test_internal(&input, &expected_out, &expected_state);
    }
}

// basic tests (linear chain)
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

// branching trie tests
#[uzu_test]
fn test_branching_f32() {
    test_branching::<f32>();
}

#[uzu_test]
fn test_branching_f16() {
    test_branching::<f16>();
}

#[uzu_test]
fn test_branching_bf16() {
    test_branching::<bf16>();
}

// edge: small dimensions
#[uzu_test]
fn test_edge_small_f32() {
    test_edge_small::<f32>();
}

#[uzu_test]
fn test_edge_small_f16() {
    test_edge_small::<f16>();
}

#[uzu_test]
fn test_edge_small_bf16() {
    test_edge_small::<bf16>();
}

// edge: kernel_size=1 (no state taps)
#[uzu_test]
fn test_edge_kernel_f32() {
    test_edge_kernel::<f32>();
}

#[uzu_test]
fn test_edge_kernel_f16() {
    test_edge_kernel::<f16>();
}

#[uzu_test]
fn test_edge_kernel_bf16() {
    test_edge_kernel::<bf16>();
}
