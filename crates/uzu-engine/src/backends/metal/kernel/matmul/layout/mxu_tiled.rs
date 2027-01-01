use std::slice::from_raw_parts_mut;

use futures_lite::future::block_on;

use crate::backends::{
    common::{
        Backend, Buffer, CommandBufferEncoding, CommandBufferExecutable, CommandBufferPending, Context, CpuBuffer,
        kernel::matmul::MatmulShape,
    },
    metal::{
        Metal,
        context::MetalContext,
        error::MetalError,
        gpu_types::matmul::{MXU_TILED_BLOCK_ROWS, MXU_TILED_PREPARE_THREADS, MXU_TILED_W2_BLOCK_ROWS},
        kernel::GemmPrepareBLayoutMetalKernel,
    },
};

fn block_rows(bits: u32) -> u32 {
    if bits == 2 {
        MXU_TILED_W2_BLOCK_ROWS
    } else {
        MXU_TILED_BLOCK_ROWS
    }
}

pub fn words_per_thread(
    k: u32,
    bits: u32,
) -> Option<u32> {
    let words_per_thread = (block_rows(bits) * (k * bits / u32::BITS)).div_ceil(MXU_TILED_PREPARE_THREADS);
    [32, 72, 160].into_iter().find(|&variant| variant >= words_per_thread)
}

/// Relays the weights in place.
pub fn prepare(
    shape: &MatmulShape,
    bits: u32,
    flip_sign: bool,
    weights: &mut <Metal as Backend>::GlobalGpuBuffer,
    context: &MetalContext,
) -> Result<(), MetalError> {
    if flip_sign {
        let bytes = unsafe { from_raw_parts_mut(weights.cpu_ptr().as_ptr().cast::<u8>(), weights.size()) };
        let (prefix, words, suffix) = bytemuck::pod_align_to_mut::<u8, u64>(bytes);
        words.iter_mut().for_each(|word| *word ^= 0x8080_8080_8080_8080);
        prefix.iter_mut().chain(suffix.iter_mut()).for_each(|code| *code ^= 0x80);
    }
    let row_words = shape.k * bits / u32::BITS;
    let variant = words_per_thread(shape.k, bits).expect("int8 eligibility admits only tileable weights");
    let mut command_buffer = context.create_command_buffer(Some("prepare GEMM B layout"), None)?;
    GemmPrepareBLayoutMetalKernel::new(context, bits, variant)?.encode(
        weights,
        row_words,
        shape.n / block_rows(bits),
        &mut command_buffer,
    );
    block_on(command_buffer.end_encoding().submit().wait_until_completed())?;
    Ok(())
}
