use half::bf16;
use uzu_engine_macros::uzu_test;

use crate::{
    backends::common::{
        Backend, BufferMut, BufferRef, Context, Kernels, gpu_types::trie::TrieNode, kernel::StatefulCausalConvKernel,
    },
    data_type::DataType,
    tests::{
        assert::assert_parity,
        helpers::{
            buffer_to_vec, create_buffer, create_buffer_with_data, create_context, for_each_backend,
            submit_command_buffer,
        },
    },
};

fn values(
    count: usize,
    seed: usize,
) -> Vec<f32> {
    (0..count).map(|i| ((i * 37 + seed * 11) % 29) as f32 / 8.0 - 1.75).collect()
}

fn to_bf16(values: &[f32]) -> Vec<bf16> {
    values.iter().copied().map(bf16::from_f32).collect()
}

const CHANNELS: usize = 8;
const KERNEL_SIZE: usize = 4;
const GROUP_SIZE: usize = 4;
const HISTORY: usize = KERNEL_SIZE - 1;

struct ConvCase {
    suffix: usize,
    has_taps: bool,
}

fn conv_expected(
    case: &ConvCase,
    input: &[f32],
    input_row_stride: usize,
    taps: &[f32],
    taps_row_stride: usize,
    weights: &[f32],
    biases: &[f32],
    tail: &[f32],
) -> Vec<f32> {
    let context: Vec<f32> = (0..HISTORY + case.suffix)
        .flat_map(|row| {
            (0..CHANNELS).map(move |channel| match row.checked_sub(HISTORY) {
                Some(token) => input[token * input_row_stride + channel],
                None => tail[row * CHANNELS + channel],
            })
        })
        .collect();
    let mut output = Vec::new();
    for token in 0..case.suffix {
        for channel in 0..CHANNELS {
            let mut sum = f64::from(biases[channel]);
            for tap in 0..KERNEL_SIZE {
                let mut weight = f64::from(weights[channel * KERNEL_SIZE + tap]);
                if case.has_taps {
                    weight += f64::from(taps[token * taps_row_stride + channel / GROUP_SIZE * KERNEL_SIZE + tap]);
                }
                sum += f64::from(context[(token + tap) * CHANNELS + channel]) * weight;
            }
            output.push(sum as f32);
        }
    }
    output
}

fn run_conv<B: Backend>(case: &ConvCase) {
    let context = create_context::<B>();
    let input_row_stride = CHANNELS + 5;
    let taps_row_stride = CHANNELS / GROUP_SIZE * KERNEL_SIZE + 3;
    let output_row_stride = 2 * CHANNELS;
    let input = to_bf16(&values(case.suffix * input_row_stride, 1));
    let input_f32: Vec<f32> = input.iter().map(|value| value.to_f32()).collect();
    let taps = to_bf16(&values(case.suffix * taps_row_stride, 2));
    let taps_f32: Vec<f32> = taps.iter().map(|value| value.to_f32()).collect();
    let weights = values(CHANNELS * KERNEL_SIZE, 3);
    let biases = values(CHANNELS, 4);
    let tail = values(HISTORY * CHANNELS, 5);

    let kernel = <B::Kernels as Kernels<B>>::StatefulCausalConvKernel::new(
        &context,
        DataType::BF16,
        CHANNELS as u32,
        KERNEL_SIZE as u32,
        case.has_taps,
        case.has_taps.then_some(GROUP_SIZE as u32),
        true,
        false,
    )
    .unwrap();
    let input_buffer = create_buffer_with_data::<B, bf16>(&context, &input);
    let taps_buffer = create_buffer_with_data::<B, bf16>(&context, &taps);
    let weights_buffer = create_buffer_with_data::<B, f32>(&context, &weights);
    let biases_buffer = create_buffer_with_data::<B, f32>(&context, &biases);
    let mut tail_buffer = create_buffer_with_data::<B, f32>(&context, &tail);
    let mut output = create_buffer_with_data::<B, bf16>(&context, &vec![bf16::ZERO; case.suffix * output_row_stride]);
    let mut command = context.create_command_buffer(None, None).unwrap();
    kernel.encode(
        &input_buffer,
        case.has_taps.then_some(&taps_buffer),
        &weights_buffer,
        Some(&biases_buffer),
        &mut tail_buffer,
        None::<&B::GlobalGpuBuffer>,
        None::<&mut B::GlobalGpuBuffer>,
        &mut output,
        case.suffix as u32,
        input_row_stride as u32,
        case.has_taps.then_some(taps_row_stride as u32),
        output_row_stride as u32,
        &mut command,
    );
    submit_command_buffer(command);

    let expected =
        conv_expected(case, &input_f32, input_row_stride, &taps_f32, taps_row_stride, &weights, &biases, &tail);
    let output: Vec<f32> = buffer_to_vec::<B, bf16>(&context, &output).iter().map(|value| value.to_f32()).collect();
    let written: Vec<f32> = output.chunks(output_row_stride).flat_map(|row| row[..CHANNELS].iter().copied()).collect();
    let label = format!("{} conv suffix={} taps={}", std::any::type_name::<B>(), case.suffix, case.has_taps);
    assert_parity(&label, &expected, &written, 1e-2, 1e-2);
    assert!(
        output.chunks(output_row_stride).all(|row| row[CHANNELS..].iter().all(|&value| value == 0.0)),
        "{label}: wrote past its channels"
    );
    let history: Vec<f32> = tail
        .iter()
        .copied()
        .chain(input_f32.chunks(input_row_stride).flat_map(|row| row[..CHANNELS].iter().copied()))
        .collect();
    assert_eq!(
        buffer_to_vec::<B, f32>(&context, &tail_buffer),
        history[history.len() - HISTORY * CHANNELS..],
        "{label}: tail"
    );
}

#[uzu_test]
fn stateful_causal_conv_matches_reference() {
    for suffix in [1, 2, 7] {
        for has_taps in [false, true] {
            let case = ConvCase {
                suffix,
                has_taps,
            };
            for_each_backend!(|B| run_conv::<B>(&case));
        }
    }
}

fn run_conv_chunks<B: Backend>(chunks: &[usize]) -> Vec<f32> {
    const TOKENS: usize = 7;
    assert_eq!(chunks.iter().sum::<usize>(), TOKENS);
    let context = create_context::<B>();
    let taps_row_stride = CHANNELS / GROUP_SIZE * KERNEL_SIZE;
    let input = to_bf16(&values(TOKENS * CHANNELS, 11));
    let taps = to_bf16(&values(TOKENS * taps_row_stride, 12));
    let conv = <B::Kernels as Kernels<B>>::StatefulCausalConvKernel::new(
        &context,
        DataType::BF16,
        CHANNELS as u32,
        KERNEL_SIZE as u32,
        true,
        Some(GROUP_SIZE as u32),
        false,
        false,
    )
    .unwrap();
    let input_buffer = create_buffer_with_data::<B, bf16>(&context, &input);
    let taps_buffer = create_buffer_with_data::<B, bf16>(&context, &taps);
    let weights = create_buffer_with_data::<B, f32>(&context, &values(CHANNELS * KERNEL_SIZE, 13));
    let mut tail = create_buffer_with_data::<B, f32>(&context, &[0.0; HISTORY * CHANNELS]);
    let mut output = create_buffer::<B, bf16>(&context, TOKENS * CHANNELS);
    let mut command = context.create_command_buffer(None, None).unwrap();
    let mut start = 0;
    for &length in chunks {
        conv.encode(
            input_buffer.subrange(start * CHANNELS * 2..),
            Some(taps_buffer.subrange(start * taps_row_stride * 2..)),
            &weights,
            None::<&B::GlobalGpuBuffer>,
            &mut tail,
            None::<&B::GlobalGpuBuffer>,
            None::<&mut B::GlobalGpuBuffer>,
            (&mut output).subrange_mut(start * CHANNELS * 2..),
            length as u32,
            CHANNELS as u32,
            Some(taps_row_stride as u32),
            CHANNELS as u32,
            &mut command,
        );
        start += length;
    }
    submit_command_buffer(command);
    buffer_to_vec::<B, bf16>(&context, &output).iter().map(|value| value.to_f32()).collect()
}

#[uzu_test]
fn stateful_causal_conv_chunks_match_whole() {
    for_each_backend!(|B| {
        let whole = run_conv_chunks::<B>(&[7]);
        for chunks in [&[2, 5][..], &[1, 1, 1, 4], &[3, 1, 3]] {
            let label = format!("{} conv in chunks {chunks:?}", std::any::type_name::<B>());
            assert_eq!(whole, run_conv_chunks::<B>(chunks), "{label}");
        }
    });
}

fn run_conv_rows<B: Backend>(
    context: &B::Context,
    rows: &[bf16],
    trie: Option<&[TrieNode]>,
) -> (Vec<bf16>, Vec<f32>, Option<Vec<f32>>) {
    let row_count = rows.len() / CHANNELS;
    let conv = <B::Kernels as Kernels<B>>::StatefulCausalConvKernel::new(
        context,
        DataType::BF16,
        CHANNELS as u32,
        KERNEL_SIZE as u32,
        false,
        None,
        false,
        trie.is_some(),
    )
    .unwrap();
    let input = create_buffer_with_data::<B, bf16>(context, rows);
    let weights = create_buffer_with_data::<B, f32>(context, &values(CHANNELS * KERNEL_SIZE, 22));
    let mut tail = create_buffer_with_data::<B, f32>(context, &values(HISTORY * CHANNELS, 23));
    let trie = trie.map(|trie| create_buffer_with_data::<B, u32>(context, bytemuck::cast_slice(trie)));
    let mut node_states = trie.as_ref().map(|_| create_buffer::<B, f32>(context, row_count * HISTORY * CHANNELS));
    let mut output = create_buffer::<B, bf16>(context, row_count * CHANNELS);
    let mut command = context.create_command_buffer(None, None).unwrap();
    conv.encode(
        &input,
        None::<&B::GlobalGpuBuffer>,
        &weights,
        None::<&B::GlobalGpuBuffer>,
        &mut tail,
        trie.as_ref(),
        node_states.as_mut(),
        &mut output,
        row_count as u32,
        CHANNELS as u32,
        None,
        CHANNELS as u32,
        &mut command,
    );
    submit_command_buffer(command);
    (
        buffer_to_vec::<B, bf16>(context, &output),
        buffer_to_vec::<B, f32>(context, &tail),
        node_states.map(|node_states| buffer_to_vec::<B, f32>(context, &node_states)),
    )
}

#[uzu_test]
fn stateful_causal_conv_trie_matches_paths() {
    let parents = [-1, 0, 0, 1, 1, 2, 5, 6];
    let path = |node: usize| {
        let mut path = vec![node];
        while parents[path[path.len() - 1]] >= 0 {
            path.push(parents[path[path.len() - 1]] as usize);
        }
        path.reverse();
        path
    };
    let trie: Vec<TrieNode> = (0..parents.len())
        .map(|node| TrieNode {
            trie_start: node as u32,
            trie_end: node as u32,
            height: path(node).len() as u32 - 1,
            parent: parents[node],
            acceptance_probability: 1.0,
        })
        .collect();
    let rows = to_bf16(&values(parents.len() * CHANNELS, 21));
    for_each_backend!(|B| {
        let context = create_context::<B>();
        let label = std::any::type_name::<B>();
        let (output, tail, node_states) = run_conv_rows::<B>(&context, &rows, Some(&trie));
        assert_eq!(tail, values(HISTORY * CHANNELS, 23), "{label}: trie convolution wrote the tail");
        let node_states = node_states.unwrap();
        for node in 0..parents.len() {
            let path_rows: Vec<bf16> =
                path(node).iter().flat_map(|&row| rows[row * CHANNELS..(row + 1) * CHANNELS].iter().copied()).collect();
            let (path_output, path_tail, _) = run_conv_rows::<B>(&context, &path_rows, None);
            assert_eq!(
                output[node * CHANNELS..(node + 1) * CHANNELS],
                path_output[path_output.len() - CHANNELS..],
                "{label}: node {node} output"
            );
            let state_size = HISTORY * CHANNELS;
            assert_eq!(
                node_states[node * state_size..(node + 1) * state_size],
                path_tail,
                "{label}: node {node} state"
            );
        }
    });
}
