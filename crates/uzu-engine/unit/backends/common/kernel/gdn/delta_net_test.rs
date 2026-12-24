use futures::executor::block_on;
use half::bf16;
use uzu_engine_macros::uzu_test;

#[cfg(backend = "metal")]
use crate::backends::metal::Metal;
use crate::{
    backends::{
        common::{
            Backend, CommandBufferEncoding, CommandBufferExecutable, CommandBufferPending, Context, Kernels,
            gpu_types::activation_type::ActivationType,
            kernel::{
                ActivationFormat, ActivationQuantization, ActivationTransform, DeltaNetConvPackKernel,
                DeltaNetConvScanKernel, DeltaNetConvUpdateKernel, DeltaNetNormGateKernel, DeltaNetPrefillKernel,
                DeltaNetPrefillPrepKernel, DeltaNetUpdateKernel, activation_transform::SUPPORTED_HADAMARD_BLOCK_SIZES,
                matmul::Int8CodeLayout,
            },
        },
        cpu::Cpu,
    },
    data_type::{DataType, DataTypeRepr},
    tests::helpers::{
        buffer_prefix_to_vec, buffer_to_vec, create_buffer, create_buffer_with_data, for_each_backend,
        for_each_non_cpu_backend, submit_command_buffer,
    },
};

fn run_conv_update<B: Backend>(
    in_proj: &[f32],
    w: &[f32],
    b: &[f32],
    state: &[f32],
    kernel_size: u32,
    conv_dim: u32,
    state_stride: u32,
) -> (Vec<f32>, Vec<f32>) {
    let context = block_on(B::Context::new()).expect("Failed to create context");

    let w_array = create_buffer_with_data::<B, f32>(&context, w);
    let b_array = create_buffer_with_data::<B, f32>(&context, b);
    let mut in_out = create_buffer_with_data::<B, f32>(&context, in_proj);
    let mut state_buffer = create_buffer_with_data::<B, f32>(&context, state);

    let kernel = <<B as Backend>::Kernels as Kernels<B>>::DeltaNetConvUpdateKernel::new(&context, DataType::F32, true)
        .expect("Failed to create kernel");

    let mut command_buffer = context.create_command_buffer(None, None).expect("Failed to create command buffer");
    kernel.encode(
        &w_array,
        Some(&b_array),
        &mut in_out,
        &mut state_buffer,
        kernel_size,
        conv_dim,
        state_stride,
        &mut command_buffer,
    );
    block_on(command_buffer.end_encoding().submit().wait_until_completed()).unwrap();

    let out = buffer_prefix_to_vec::<B, f32>(&context, &in_out, conv_dim as usize);
    let new_state = buffer_to_vec::<B, f32>(&context, &state_buffer);
    (out, new_state)
}

fn run_delta_net_update<B: Backend, T: DataTypeRepr>(
    in_proj: &[T],
    a_log: &[f32],
    dt_bias: &[f32],
    norm_weight: &[f32],
    state: &[f32],
    num_v_heads: u32,
    num_k_heads: u32,
    head_k_dim: u32,
    head_v_dim: u32,
    key_dim: u32,
    value_dim: u32,
    act_type: ActivationType,
) -> (Vec<f32>, Vec<f32>) {
    let context = block_on(B::Context::new()).expect("Failed to create context");

    let in_proj_array = create_buffer_with_data::<B, T>(&context, in_proj);
    let a_log_array = create_buffer_with_data::<B, f32>(&context, a_log);
    let dt_bias_array = create_buffer_with_data::<B, f32>(&context, dt_bias);
    let norm_weight_array = create_buffer_with_data::<B, f32>(&context, norm_weight);
    let mut state_buffer = create_buffer_with_data::<B, f32>(&context, state);
    let mut out = create_buffer::<B, T>(&context, value_dim as usize);

    let kernel = <<B as Backend>::Kernels as Kernels<B>>::DeltaNetUpdateKernel::new(
        &context,
        T::data_type(),
        head_k_dim,
        act_type,
    )
    .expect("Failed to create kernel");

    let mut command_buffer = context.create_command_buffer(None, None).expect("Failed to create command buffer");
    kernel.encode(
        &in_proj_array,
        &a_log_array,
        &dt_bias_array,
        &norm_weight_array,
        &mut state_buffer,
        &mut out,
        num_v_heads,
        num_k_heads,
        head_v_dim,
        key_dim,
        value_dim,
        1e-6f32,
        1.0,
        &mut command_buffer,
    );
    block_on(command_buffer.end_encoding().submit().wait_until_completed()).unwrap();

    let out =
        buffer_to_vec::<B, T>(&context, &out).into_iter().map(|value| value.to_f32().expect("output to f32")).collect();
    let new_state = buffer_to_vec::<B, f32>(&context, &state_buffer);
    (out, new_state)
}

fn to_activation<T: DataTypeRepr>(values: &[f32]) -> Vec<T> {
    values.iter().map(|&value| <T as num_traits::NumCast>::from(value).expect("input to activation dtype")).collect()
}

fn assert_close(
    a: &[f32],
    b: &[f32],
    atol: f32,
    rtol: f32,
    label: &str,
) {
    assert_eq!(a.len(), b.len(), "{label}: length mismatch: {} vs {}", a.len(), b.len());
    assert!(
        is_close::default().abs_tol(atol).rel_tol(rtol).all_close(a.iter().copied(), b.iter().copied()),
        "{label}: values not close enough (atol={atol:.6e}, rtol={rtol:.6e})"
    );
}

// DeltaNetConvUpdate

#[uzu_test]
fn test_delta_net_conv_update_small() {
    let conv_dim = 32;
    let kernel_size = 4;
    let tap_count = kernel_size - 1;

    let in_proj: Vec<f32> = (0..conv_dim).map(|i| ((i % 7) as f32) * 0.1 - 0.3).collect();
    let w: Vec<f32> = (0..conv_dim * kernel_size).map(|i| ((i % 11) as f32) * 0.05 - 0.2).collect();
    let b: Vec<f32> = (0..conv_dim).map(|i| ((i % 5) as f32) * 0.01).collect();
    let state: Vec<f32> = (0..conv_dim * tap_count).map(|i| ((i % 13) as f32) * 0.02 - 0.1).collect();

    let (cpu_out, cpu_state) =
        run_conv_update::<Cpu>(&in_proj, &w, &b, &state, kernel_size as u32, conv_dim as u32, tap_count as u32);
    for_each_non_cpu_backend!(|B| {
        let (gpu_out, gpu_state) =
            run_conv_update::<B>(&in_proj, &w, &b, &state, kernel_size as u32, conv_dim as u32, tap_count as u32);

        assert_close(&cpu_out, &gpu_out, 1e-4, 1e-3, "ConvUpdate output");
        assert_close(&cpu_state, &gpu_state, 1e-5, 1e-4, "ConvUpdate state");
    });
}

// DeltaNetConvPack + DeltaNetConvScan

fn test_delta_net_conv_scan_impl<B: Backend>(
    suffix_len: usize,
    tile_tokens: usize,
) {
    let conv_dim = 32;
    let kernel_size: usize = 4;
    let tap_count = kernel_size - 1;
    let extra_dim = 16;
    let total_proj_dim = conv_dim + extra_dim;

    let w: Vec<f32> = (0..conv_dim * kernel_size).map(|i| ((i % 11) as f32) * 0.05 - 0.2).collect();
    let b: Vec<f32> = (0..conv_dim).map(|i| ((i % 5) as f32) * 0.01).collect();
    let init_state: Vec<f32> = (0..conv_dim * tap_count).map(|i| ((i % 13) as f32) * 0.02 - 0.1).collect();
    let in_proj: Vec<bf16> =
        (0..suffix_len * total_proj_dim).map(|i| bf16::from_f32(((i % 37) as f32) * 0.02 - 0.3)).collect();
    let in_proj_f32: Vec<f32> = in_proj.iter().copied().map(f32::from).collect();

    // Reference: decode conv token-by-token
    let mut ref_state = init_state.clone();
    let mut ref_outputs = vec![0.0f32; suffix_len * conv_dim];
    for t in 0..suffix_len {
        let token_in: Vec<f32> = in_proj_f32[t * total_proj_dim..t * total_proj_dim + conv_dim].to_vec();
        let (out, new_state) = run_conv_update::<Cpu>(
            &token_in,
            &w,
            &b,
            &ref_state,
            kernel_size as u32,
            conv_dim as u32,
            tap_count as u32,
        );
        ref_state = new_state;
        ref_outputs[t * conv_dim..(t + 1) * conv_dim].copy_from_slice(&out);
    }
    let ref_outputs: Vec<f32> = ref_outputs.iter().copied().map(|value| f32::from(bf16::from_f32(value))).collect();

    // Test: DeltaNetConvPack + DeltaNetConvScan on backend B
    let context = block_on(B::Context::new()).expect("context");
    let mut state_array = create_buffer_with_data::<B, f32>(&context, &init_state);
    let mut in_proj_array = create_buffer_with_data::<B, bf16>(&context, &in_proj);
    let w_array = create_buffer_with_data::<B, f32>(&context, &w);
    let b_array = create_buffer_with_data::<B, f32>(&context, &b);

    let num_tiles = suffix_len.div_ceil(tile_tokens);
    let mut packed_array = create_buffer::<B, f32>(&context, num_tiles * tap_count * conv_dim);

    let pack_kernel = <<B as Backend>::Kernels as Kernels<B>>::DeltaNetConvPackKernel::new(
        &context,
        DataType::BF16,
        kernel_size as u32,
    )
    .expect("pack");
    let scan_kernel = <<B as Backend>::Kernels as Kernels<B>>::DeltaNetConvScanKernel::new(
        &context,
        DataType::BF16,
        kernel_size as u32,
        true,
    )
    .expect("scan");

    let mut command_buffer = context.create_command_buffer(None, None).expect("Failed to create command buffer");
    pack_kernel.encode(
        &state_array,
        &in_proj_array,
        &mut packed_array,
        suffix_len as u32,
        tile_tokens as u32,
        total_proj_dim as u32,
        conv_dim as u32,
        &mut command_buffer,
    );
    scan_kernel.encode(
        &packed_array,
        &w_array,
        Some(&b_array),
        &mut in_proj_array,
        &mut state_array,
        suffix_len as u32,
        tile_tokens as u32,
        conv_dim as u32,
        total_proj_dim as u32,
        &mut command_buffer,
    );
    block_on(command_buffer.end_encoding().submit().wait_until_completed()).unwrap();

    let in_proj_result: Vec<bf16> = buffer_to_vec(&*context, &in_proj_array);
    let in_proj_result: Vec<f32> = in_proj_result.into_iter().map(f32::from).collect();
    let mut scan_outputs = vec![0.0f32; suffix_len * conv_dim];
    for t in 0..suffix_len {
        scan_outputs[t * conv_dim..(t + 1) * conv_dim]
            .copy_from_slice(&in_proj_result[t * total_proj_dim..t * total_proj_dim + conv_dim]);
        // channels past conv_dim are untouched
        assert_eq!(
            in_proj_result[t * total_proj_dim + conv_dim..(t + 1) * total_proj_dim],
            in_proj_f32[t * total_proj_dim + conv_dim..(t + 1) * total_proj_dim],
        );
    }
    let scan_state: Vec<f32> = buffer_to_vec(&*context, &state_array);

    assert_close(&ref_outputs, &scan_outputs, 1e-4, 1e-3, "ConvScan output");
    assert_close(&ref_state, &scan_state, 1e-5, 1e-4, "ConvScan state");
}

#[uzu_test]
fn test_delta_net_conv_scan() {
    // single partial tile, shorter than the conv window, exact tiles, several tiles with a partial last one
    for (suffix_len, tile_tokens) in [(2, 32), (96, 32), (100, 32), (70, 8)] {
        for_each_backend!(|B| test_delta_net_conv_scan_impl::<B>(suffix_len, tile_tokens));
    }
}

// DeltaNetUpdate (decode)

// The reference is the CPU f32 kernel on the same rounded inputs; a_log, dt_bias, norm weight and state stay f32
fn test_delta_net_update_impl<T: DataTypeRepr>(
    act_type: ActivationType,
    num_v_heads: usize,
    num_k_heads: usize,
    head_k_dim: usize,
    head_v_dim: usize,
    output_atol: f32,
    output_rtol: f32,
    label: &str,
) {
    let key_dim = num_k_heads * head_k_dim;
    let value_dim = num_v_heads * head_v_dim;
    let conv_dim = 2 * key_dim + value_dim;
    let total_proj_dim = conv_dim + value_dim + num_v_heads + num_v_heads;
    let state_size = num_v_heads * head_k_dim * head_v_dim;

    let in_proj: Vec<f32> = (0..total_proj_dim).map(|i| ((i % 37) as f32) * 0.02 - 0.3).collect();
    let a_log: Vec<f32> = (0..num_v_heads).map(|i| -1.5 + (i as f32) * 0.05).collect();
    let dt_bias: Vec<f32> = (0..num_v_heads).map(|i| 0.3 + (i as f32) * 0.02).collect();
    let norm_weight: Vec<f32> = (0..head_v_dim).map(|i| 0.9 + (i as f32) * 0.001).collect();
    let state: Vec<f32> = (0..state_size).map(|i| ((i % 29) as f32) * 0.005 - 0.05).collect();
    let in_proj_typed: Vec<T> = to_activation(&in_proj);
    let reference_in_proj: Vec<f32> =
        in_proj_typed.iter().map(|value| value.to_f32().expect("activation dtype to f32")).collect();

    let (ref_out, ref_state) = run_delta_net_update::<Cpu, f32>(
        &reference_in_proj,
        &a_log,
        &dt_bias,
        &norm_weight,
        &state,
        num_v_heads as u32,
        num_k_heads as u32,
        head_k_dim as u32,
        head_v_dim as u32,
        key_dim as u32,
        value_dim as u32,
        act_type,
    );

    for_each_backend!(|B| {
        let (out, new_state) = run_delta_net_update::<B, T>(
            &in_proj_typed,
            &a_log,
            &dt_bias,
            &norm_weight,
            &state,
            num_v_heads as u32,
            num_k_heads as u32,
            head_k_dim as u32,
            head_v_dim as u32,
            key_dim as u32,
            value_dim as u32,
            act_type,
        );
        let backend = std::any::type_name::<B>();
        assert_close(&ref_out, &out, output_atol, output_rtol, &format!("{label} output on {backend}"));
        assert_close(&ref_state, &new_state, 1e-4, 1e-3, &format!("{label} state on {backend}"));
    });
}

#[uzu_test]
fn test_delta_net_update_qwen35_shapes() {
    test_delta_net_update_impl::<f32>(ActivationType::SILU, 48, 16, 128, 128, 1e-3, 1e-2, "DeltaNetUpdate Qwen3.5");
}

#[uzu_test]
fn test_delta_net_update_qwen35_shapes_bf16() {
    test_delta_net_update_impl::<bf16>(
        ActivationType::SILU,
        48,
        16,
        128,
        128,
        2e-2,
        5e-2,
        "DeltaNetUpdate Qwen3.5 BF16",
    );
}

#[uzu_test]
fn test_delta_net_update_sigmoid_gate() {
    test_delta_net_update_impl::<f32>(ActivationType::SIGMOID, 48, 16, 128, 128, 1e-3, 1e-2, "DeltaNetUpdate Sigmoid");
}

// DeltaNetPrefill + NormGate

fn run_prefill_with_norm_gate_typed<B: Backend, T: DataTypeRepr>(
    in_proj: &[T],
    a_log: &[f32],
    dt_bias: &[f32],
    norm_weight: &[f32],
    state: &[f32],
    num_v_heads: usize,
    num_k_heads: usize,
    head_k_dim: usize,
    head_v_dim: usize,
    suffix_len: usize,
    act_type: ActivationType,
) -> (Vec<f32>, Vec<f32>) {
    let key_dim = num_k_heads * head_k_dim;
    let value_dim = num_v_heads * head_v_dim;
    let conv_dim = 2 * key_dim + value_dim;
    let total_proj_dim = conv_dim + value_dim + num_v_heads + num_v_heads;
    let num_dv_groups = head_v_dim.div_ceil(16) as u32;

    let context = block_on(<B as Backend>::Context::new()).expect("context");
    let in_proj_array = create_buffer_with_data::<B, T>(&context, in_proj);
    let a_log_array = create_buffer_with_data::<B, f32>(&context, a_log);
    let dt_bias_array = create_buffer_with_data::<B, f32>(&context, dt_bias);
    let norm_weight_array = create_buffer_with_data::<B, f32>(&context, norm_weight);
    let mut state_array = create_buffer_with_data::<B, f32>(&context, state);
    let mut out_array = create_buffer::<B, T>(&context, suffix_len * value_dim);
    let mut q_norm_array = create_buffer::<B, f32>(&context, suffix_len * key_dim);
    let mut k_norm_array = create_buffer::<B, f32>(&context, suffix_len * key_dim);

    let mut beta_array = create_buffer::<B, f32>(&context, suffix_len * num_v_heads);
    let mut decay_array = create_buffer::<B, f32>(&context, suffix_len * num_v_heads);

    let prep_k = <<B as Backend>::Kernels as Kernels<B>>::DeltaNetPrefillPrepKernel::new(
        &context,
        T::data_type(),
        DataType::F32,
        head_k_dim as u32,
        false,
    )
    .unwrap();
    let prefill_k = <<B as Backend>::Kernels as Kernels<B>>::DeltaNetPrefillKernel::new(
        &context,
        T::data_type(),
        head_k_dim as u32,
    )
    .unwrap();
    let mut command_buffer = context.create_command_buffer(None, None).expect("Failed to create command buffer");
    prep_k.encode(
        &in_proj_array,
        &a_log_array,
        &dt_bias_array,
        &mut q_norm_array,
        &mut k_norm_array,
        &mut beta_array,
        &mut decay_array,
        num_v_heads as u32,
        num_k_heads as u32,
        key_dim as u32,
        value_dim as u32,
        suffix_len as u32,
        &mut command_buffer,
    );
    prefill_k.encode(
        &q_norm_array,
        &k_norm_array,
        &beta_array,
        &decay_array,
        &in_proj_array,
        &mut state_array,
        &mut out_array,
        num_v_heads as u32,
        num_k_heads as u32,
        head_v_dim as u32,
        key_dim as u32,
        value_dim as u32,
        suffix_len as u32,
        num_dv_groups,
        &mut command_buffer,
    );
    let mut norm_gate = |size,
                         codes: Option<&mut B::GlobalGpuBuffer>,
                         scales: Option<&mut B::GlobalGpuBuffer>,
                         signs: Option<&B::GlobalGpuBuffer>| {
        <B::Kernels as Kernels<B>>::DeltaNetNormGateKernel::new(&context, T::data_type(), act_type, size)
            .unwrap()
            .encode(
                &mut out_array,
                &in_proj_array,
                &norm_weight_array,
                codes,
                scales,
                signs,
                num_v_heads as u32,
                head_v_dim as u32,
                value_dim as u32,
                conv_dim as u32,
                total_proj_dim as u32,
                1e-6,
                1.0,
                suffix_len as u32,
                &mut command_buffer,
            );
    };
    // The fused path leaves the prefill output intact for the in-place reference below.
    let int8 = (B::NAME == "metal").then(|| {
        let signs = create_buffer_with_data::<B, i32>(&context, &[1, -1, 1].repeat(value_dim.div_ceil(3))[..value_dim]);
        let outputs = SUPPORTED_HADAMARD_BLOCK_SIZES.map(|size| {
            let mut codes = create_buffer::<B, i8>(&context, suffix_len * value_dim);
            let mut scales = create_buffer::<B, f32>(&context, suffix_len * num_v_heads);
            norm_gate(size, Some(&mut codes), Some(&mut scales), Some(&signs));
            (size, codes, scales)
        });
        (signs, outputs)
    });
    norm_gate(0, None, None, None);
    submit_command_buffer(command_buffer);

    if let Some((signs, outputs)) = int8 {
        let dim = head_v_dim as u32;
        let quantization = ActivationQuantization::new(dim, dim, false, Int8CodeLayout::Sequential).unwrap();
        let mut expected_codes = create_buffer::<B, i8>(&context, suffix_len * value_dim);
        let mut expected_scales = create_buffer::<B, f32>(&context, suffix_len * num_v_heads);
        for (size, codes, scales) in outputs {
            let mut cmd = context.create_command_buffer(None, None).unwrap();
            ActivationTransform::<B>::quantize(&context, T::data_type(), size, ActivationFormat::Int8(quantization))
                .unwrap()
                .encode_quantize(
                    &out_array,
                    &mut expected_codes,
                    &mut expected_scales,
                    None::<&mut B::GlobalGpuBuffer>,
                    Some(&signs),
                    suffix_len as u32,
                    value_dim as u32,
                    &mut cmd,
                );
            submit_command_buffer(cmd);
            assert_eq!(buffer_to_vec::<B, i8>(&context, &codes), buffer_to_vec::<B, i8>(&context, &expected_codes));
            assert_eq!(buffer_to_vec::<B, f32>(&context, &scales), buffer_to_vec::<B, f32>(&context, &expected_scales));
        }
    }

    let out: Vec<T> = buffer_to_vec(&*context, &out_array);
    let out = out.into_iter().map(|value| value.to_f32().expect("output to f32")).collect();
    let state = buffer_to_vec(&*context, &state_array);
    (out, state)
}

fn test_prefill_norm_gate_impl<T: DataTypeRepr>(
    act_type: ActivationType,
    num_v_heads: usize,
    num_k_heads: usize,
    head_k_dim: usize,
    head_v_dim: usize,
    suffix_len: usize,
    output_atol: f32,
    output_rtol: f32,
    label: &str,
) {
    let key_dim = num_k_heads * head_k_dim;
    let value_dim = num_v_heads * head_v_dim;
    let conv_dim = 2 * key_dim + value_dim;
    let total_proj_dim = conv_dim + value_dim + num_v_heads + num_v_heads;
    let state_size = num_v_heads * head_k_dim * head_v_dim;

    let in_proj: Vec<f32> = (0..suffix_len * total_proj_dim).map(|i| ((i % 37) as f32) * 0.02 - 0.3).collect();
    let in_proj_typed: Vec<T> = in_proj
        .iter()
        .copied()
        .map(|value| <T as num_traits::NumCast>::from(value).expect("input to activation dtype"))
        .collect();
    let reference_in_proj: Vec<f32> = in_proj_typed
        .iter()
        .copied()
        .map(|value| <f32 as num_traits::NumCast>::from(value).expect("activation dtype to f32"))
        .collect();
    let a_log: Vec<f32> = (0..num_v_heads).map(|i| -1.5 + (i as f32) * 0.05).collect();
    let dt_bias: Vec<f32> = (0..num_v_heads).map(|i| 0.3 + (i as f32) * 0.02).collect();
    let norm_weight: Vec<f32> = (0..head_v_dim).map(|i| 0.9 + (i as f32) * 0.001).collect();
    let state: Vec<f32> = (0..state_size).map(|i| ((i % 29) as f32) * 0.005 - 0.05).collect();

    // Reference: fused decode kernel token-by-token
    let mut ref_state = state.clone();
    let mut ref_outputs = vec![0.0f32; suffix_len * value_dim];
    for token_index in 0..suffix_len {
        let token_in: Vec<f32> =
            reference_in_proj[token_index * total_proj_dim..(token_index + 1) * total_proj_dim].to_vec();
        let (out, new_state) = run_delta_net_update::<Cpu, f32>(
            &token_in,
            &a_log,
            &dt_bias,
            &norm_weight,
            &ref_state,
            num_v_heads as u32,
            num_k_heads as u32,
            head_k_dim as u32,
            head_v_dim as u32,
            key_dim as u32,
            value_dim as u32,
            act_type,
        );
        ref_state = new_state;
        ref_outputs[token_index * value_dim..(token_index + 1) * value_dim].copy_from_slice(&out);
    }

    for_each_backend!(|B| {
        let (out, new_state) = run_prefill_with_norm_gate_typed::<B, T>(
            &in_proj_typed,
            &a_log,
            &dt_bias,
            &norm_weight,
            &state,
            num_v_heads,
            num_k_heads,
            head_k_dim,
            head_v_dim,
            suffix_len,
            act_type,
        );
        let backend = std::any::type_name::<B>();
        assert_close(&ref_outputs, &out, output_atol, output_rtol, &format!("{label} output on {backend}"));
        assert_close(&ref_state, &new_state, 1e-3, 1e-2, &format!("{label} state on {backend}"));
    });
}

#[uzu_test]
fn test_delta_net_prefill_qwen35_shapes_bf16() {
    test_prefill_norm_gate_impl::<bf16>(
        ActivationType::SILU,
        48,
        16,
        128,
        128,
        32,
        2e-2,
        5e-2,
        "Prefill+NormGate Qwen3.5 BF16",
    );
}

#[uzu_test]
fn test_delta_net_prefill_sigmoid_gate() {
    test_prefill_norm_gate_impl::<bf16>(
        ActivationType::SIGMOID,
        48,
        16,
        128,
        128,
        32,
        2e-2,
        5e-2,
        "Prefill+NormGate Sigmoid",
    );
}

#[uzu_test]
fn test_delta_net_prefill_partial_head_group() {
    test_prefill_norm_gate_impl::<bf16>(
        ActivationType::SIGMOID,
        6,
        2,
        128,
        128,
        8,
        2e-2,
        5e-2,
        "Prefill+NormGate partial head group",
    );
}

#[uzu_test]
fn test_delta_net_prefill_prep() {
    let num_v_heads = 48usize;
    let num_k_heads = 16usize;
    let head_k_dim = 128usize;
    let head_v_dim = 128usize;
    let suffix_len = 8usize;

    let key_dim = num_k_heads * head_k_dim;
    let value_dim = num_v_heads * head_v_dim;
    let conv_dim = 2 * key_dim + value_dim;
    let total_proj_dim = conv_dim + value_dim + num_v_heads + num_v_heads;

    let in_proj: Vec<bf16> =
        (0..suffix_len * total_proj_dim).map(|i| bf16::from_f32(((i % 37) as f32) * 0.02 - 0.3)).collect();
    let a_log: Vec<f32> = (0..num_v_heads).map(|i| -1.5 + (i as f32) * 0.05).collect();
    let dt_bias: Vec<f32> = (0..num_v_heads).map(|i| 0.3 + (i as f32) * 0.02).collect();

    // CPU reference via Kernels trait
    let cpu_ctx = block_on(<Cpu as Backend>::Context::new()).expect("cpu context");
    let cpu_in_proj = create_buffer_with_data::<Cpu, bf16>(&cpu_ctx, &in_proj);
    let cpu_a_log = create_buffer_with_data::<Cpu, f32>(&cpu_ctx, &a_log);
    let cpu_dt_bias = create_buffer_with_data::<Cpu, f32>(&cpu_ctx, &dt_bias);
    let mut cpu_q = create_buffer::<Cpu, bf16>(&cpu_ctx, suffix_len * key_dim);
    let mut cpu_k = create_buffer::<Cpu, bf16>(&cpu_ctx, suffix_len * key_dim);
    let mut cpu_beta = create_buffer::<Cpu, f32>(&cpu_ctx, suffix_len * num_v_heads);
    let mut cpu_decay = create_buffer::<Cpu, f32>(&cpu_ctx, suffix_len * num_v_heads);

    let cpu_prep = <<Cpu as Backend>::Kernels as Kernels<Cpu>>::DeltaNetPrefillPrepKernel::new(
        &cpu_ctx,
        DataType::BF16,
        DataType::BF16,
        head_k_dim as u32,
        false,
    )
    .unwrap();
    let mut cpu_enc = cpu_ctx.create_command_buffer(None, None).expect("command buffer");
    cpu_prep.encode(
        &cpu_in_proj,
        &cpu_a_log,
        &cpu_dt_bias,
        &mut cpu_q,
        &mut cpu_k,
        &mut cpu_beta,
        &mut cpu_decay,
        num_v_heads as u32,
        num_k_heads as u32,
        key_dim as u32,
        value_dim as u32,
        suffix_len as u32,
        &mut cpu_enc,
    );
    block_on(cpu_enc.end_encoding().submit().wait_until_completed()).unwrap();

    let ref_q = buffer_to_vec::<Cpu, bf16>(&cpu_ctx, &cpu_q).into_iter().map(f32::from).collect::<Vec<_>>();
    let ref_k = buffer_to_vec::<Cpu, bf16>(&cpu_ctx, &cpu_k).into_iter().map(f32::from).collect::<Vec<_>>();
    let ref_beta: Vec<f32> = buffer_to_vec(&*cpu_ctx, &cpu_beta);
    let ref_decay: Vec<f32> = buffer_to_vec(&*cpu_ctx, &cpu_decay);

    for_each_non_cpu_backend!(|B| {
        let context = block_on(<B as Backend>::Context::new()).expect("context");
        let in_proj_array = create_buffer_with_data::<B, bf16>(&context, &in_proj);
        let a_log_array = create_buffer_with_data::<B, f32>(&context, &a_log);
        let dt_bias_array = create_buffer_with_data::<B, f32>(&context, &dt_bias);
        let mut q_norm_array = create_buffer::<B, bf16>(&context, suffix_len * key_dim);
        let mut k_norm_array = create_buffer::<B, bf16>(&context, suffix_len * key_dim);

        let mut beta_array = create_buffer::<B, f32>(&context, suffix_len * num_v_heads);
        let mut decay_array = create_buffer::<B, f32>(&context, suffix_len * num_v_heads);

        let prep_k = <<B as Backend>::Kernels as Kernels<B>>::DeltaNetPrefillPrepKernel::new(
            &context,
            DataType::BF16,
            DataType::BF16,
            head_k_dim as u32,
            false,
        )
        .unwrap();

        let mut command_buffer = context.create_command_buffer(None, None).expect("command buffer");
        prep_k.encode(
            &in_proj_array,
            &a_log_array,
            &dt_bias_array,
            &mut q_norm_array,
            &mut k_norm_array,
            &mut beta_array,
            &mut decay_array,
            num_v_heads as u32,
            num_k_heads as u32,
            key_dim as u32,
            value_dim as u32,
            suffix_len as u32,
            &mut command_buffer,
        );
        block_on(command_buffer.end_encoding().submit().wait_until_completed()).unwrap();

        let gpu_q = buffer_to_vec::<B, bf16>(&context, &q_norm_array).into_iter().map(f32::from).collect::<Vec<_>>();
        let gpu_k = buffer_to_vec::<B, bf16>(&context, &k_norm_array).into_iter().map(f32::from).collect::<Vec<_>>();
        let gpu_beta: Vec<f32> = buffer_to_vec(&*context, &beta_array);
        let gpu_decay: Vec<f32> = buffer_to_vec(&*context, &decay_array);

        assert_close(&gpu_q, &ref_q, 1e-4, 1e-3, "prep q_norm");
        assert_close(&gpu_k, &ref_k, 1e-4, 1e-3, "prep k_norm");
        assert_close(&gpu_beta, &ref_beta, 1e-4, 1e-3, "prep beta");
        assert_close(&gpu_decay, &ref_decay, 1e-4, 1e-3, "prep decay");
    });
}

#[cfg(backend = "metal")]
#[uzu_test]
#[ignore]
fn bench_delta_net_prefill() {
    use crate::tests::perf::run_perf_with_warmup;

    let num_v_heads = 48usize;
    let num_k_heads = 16usize;
    let head_k_dim = 128usize;
    let head_v_dim = 128usize;
    let suffix_len = 32usize;

    let key_dim = num_k_heads * head_k_dim;
    let value_dim = num_v_heads * head_v_dim;
    let conv_dim = 2 * key_dim + value_dim;
    let total_proj_dim = conv_dim + value_dim + num_v_heads + num_v_heads;
    let state_size = num_v_heads * head_k_dim * head_v_dim;

    let in_proj: Vec<bf16> =
        (0..suffix_len * total_proj_dim).map(|i| bf16::from_f32(((i % 37) as f32) * 0.02 - 0.3)).collect();
    let a_log: Vec<f32> = (0..num_v_heads).map(|i| -1.5 + (i as f32) * 0.05).collect();
    let dt_bias: Vec<f32> = (0..num_v_heads).map(|i| 0.3 + (i as f32) * 0.02).collect();
    let norm_weight: Vec<f32> = (0..head_v_dim).map(|i| 0.9 + (i as f32) * 0.001).collect();

    let context = block_on(<Metal as Backend>::Context::new()).expect("context");
    let in_proj_array = create_buffer_with_data::<Metal, bf16>(&context, &in_proj);
    let a_log_array = create_buffer_with_data::<Metal, f32>(&context, &a_log);
    let dt_bias_array = create_buffer_with_data::<Metal, f32>(&context, &dt_bias);
    let norm_weight_array = create_buffer_with_data::<Metal, f32>(&context, &norm_weight);
    let mut out_array = create_buffer::<Metal, bf16>(&context, suffix_len * value_dim);
    let mut q_norm_array = create_buffer::<Metal, bf16>(&context, suffix_len * key_dim);
    let mut k_norm_array = create_buffer::<Metal, bf16>(&context, suffix_len * key_dim);

    let mut beta_array = create_buffer::<Metal, f32>(&context, suffix_len * num_v_heads);
    let mut decay_array = create_buffer::<Metal, f32>(&context, suffix_len * num_v_heads);

    let num_dv_groups = head_v_dim.div_ceil(16) as u32;

    let prep_k = <<Metal as Backend>::Kernels as Kernels<Metal>>::DeltaNetPrefillPrepKernel::new(
        &context,
        DataType::BF16,
        DataType::F32,
        head_k_dim as u32,
        false,
    )
    .unwrap();
    let prefill_k = <<Metal as Backend>::Kernels as Kernels<Metal>>::DeltaNetPrefillKernel::new(
        &context,
        DataType::BF16,
        head_k_dim as u32,
    )
    .unwrap();
    let norm_k = <<Metal as Backend>::Kernels as Kernels<Metal>>::DeltaNetNormGateKernel::new(
        &context,
        DataType::BF16,
        ActivationType::SILU,
        0,
    )
    .unwrap();

    eprintln!("\n=== DeltaNet Prefill Benchmark (Qwen3.5 shapes) ===");
    eprintln!(
        "  heads={num_v_heads} k_heads={num_k_heads} head_k={head_k_dim} head_v={head_v_dim} tokens={suffix_len}"
    );
    eprintln!("  state_size={state_size} ({:.2} MB)", state_size as f64 * 4.0 / 1024.0 / 1024.0);

    let prep_result = run_perf_with_warmup("prep_only", 5, 50, || {
        let mut command_buffer = context.create_command_buffer(None, None).expect("command buffer");
        prep_k.encode(
            &in_proj_array,
            &a_log_array,
            &dt_bias_array,
            &mut q_norm_array,
            &mut k_norm_array,
            &mut beta_array,
            &mut decay_array,
            num_v_heads as u32,
            num_k_heads as u32,
            key_dim as u32,
            value_dim as u32,
            suffix_len as u32,
            &mut command_buffer,
        );
        block_on(command_buffer.end_encoding().submit().wait_until_completed()).unwrap();
    });
    prep_result.print();

    // Benchmark prep + prefill + norm_gate (production path)
    let mut state_array = create_buffer::<Metal, f32>(&context, state_size);

    let prefill_result = run_perf_with_warmup("prep+prefill+norm_gate", 5, 50, || {
        let mut command_buffer = context.create_command_buffer(None, None).expect("command buffer");
        command_buffer.encode_fill(&mut state_array, 0);
        prep_k.encode(
            &in_proj_array,
            &a_log_array,
            &dt_bias_array,
            &mut q_norm_array,
            &mut k_norm_array,
            &mut beta_array,
            &mut decay_array,
            num_v_heads as u32,
            num_k_heads as u32,
            key_dim as u32,
            value_dim as u32,
            suffix_len as u32,
            &mut command_buffer,
        );
        prefill_k.encode(
            &q_norm_array,
            &k_norm_array,
            &beta_array,
            &decay_array,
            &in_proj_array,
            &mut state_array,
            &mut out_array,
            num_v_heads as u32,
            num_k_heads as u32,
            head_v_dim as u32,
            key_dim as u32,
            value_dim as u32,
            suffix_len as u32,
            num_dv_groups,
            &mut command_buffer,
        );
        norm_k.encode(
            &mut out_array,
            &in_proj_array,
            &norm_weight_array,
            None::<&mut <Metal as Backend>::GlobalGpuBuffer>,
            None::<&mut <Metal as Backend>::GlobalGpuBuffer>,
            None::<&<Metal as Backend>::GlobalGpuBuffer>,
            num_v_heads as u32,
            head_v_dim as u32,
            value_dim as u32,
            conv_dim as u32,
            total_proj_dim as u32,
            1e-6f32,
            1.0,
            suffix_len as u32,
            &mut command_buffer,
        );
        block_on(command_buffer.end_encoding().submit().wait_until_completed()).unwrap();
    });
    prefill_result.print();
}
