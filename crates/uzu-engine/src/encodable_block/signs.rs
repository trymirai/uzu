use crate::{
    backends::common::{Backend, Context, CpuBuffer, GlobalBufferCpuGpu},
    safetensors::{ParameterLoaderError, ParameterTree},
};

// TODO: only support packed storage
/// Match PackedHadamardSpec. Bit i % 32 is set for a negative sign at channel i.
pub fn pack_signs(signs: &[i32]) -> Box<[u32]> {
    signs
        .chunks(32)
        .map(|chunk| {
            let mut word = 0;
            for (bit, &sign) in chunk.iter().enumerate() {
                word |= u32::from(sign < 0) << bit;
            }
            word
        })
        .collect()
}

pub async fn read_legacy_signs<B: Backend>(
    tree: &ParameterTree<'_, B>,
    name: &str,
    channels: u32,
) -> Result<Box<[u32]>, ParameterLoaderError<B>> {
    let signs = tree.read_slice::<i32>(name, &[channels]).await?;
    Ok(pack_signs(&signs))
}

pub async fn load_legacy_signs<B: Backend>(
    tree: &ParameterTree<'_, B>,
    name: &str,
    channels: u32,
    context: &B::Context,
) -> Result<B::GlobalGpuBuffer, ParameterLoaderError<B>> {
    let words = read_legacy_signs(tree, name, channels).await?;
    sign_buffer::<B>(context, &words).map_err(ParameterLoaderError::BackendError)
}

pub fn sign_buffer<B: Backend>(
    context: &B::Context,
    words: &[u32],
) -> Result<B::GlobalGpuBuffer, B::Error> {
    let mut buffer = context.create_buffer_cpu_gpu(size_of_val(words))?;
    buffer.copyin(words);
    buffer.handoff()
}
