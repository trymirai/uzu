use std::collections::{HashMap, hash_map::Entry};

use parking_lot::Mutex;

use crate::{
    backends::common::{
        Backend, BufferMut, BufferRef, CommandBufferEncoding, Encoder, Kernels, kernel::UnifiedSamplingKernel,
    },
    data_type::DataType,
};

pub trait UnifiedSampling<B: Backend>: Sized + Send + Sync {
    fn new(
        context: &B::Context,
        data_type: DataType,
    ) -> Result<Self, B::Error>;

    fn encode(
        &self,
        logits: impl BufferRef<B>,
        output: impl BufferMut<B>,
        seeds: Option<impl BufferRef<B>>,
        bitmask: Option<impl BufferRef<B>>,
        temperature: Option<f32>,
        top_k: Option<u32>,
        top_p: Option<f32>,
        min_p: Option<f32>,
        vocab_size: u32,
        rows: u32,
        command_buffer: &mut Encoder<B>,
    ) -> Result<(), B::Error>;
}

#[derive(PartialEq, Eq, Hash)]
struct UnifiedSamplingKey {
    threadgroups_per_row: u32,
    is_stochastic: bool,
    has_bitmask: bool,
    has_temperature: bool,
    has_top_k: bool,
    has_top_p: bool,
    has_min_p: bool,
}

pub struct UnifiedSamplingKernels<B: Backend> {
    data_type: DataType,
    kernels: Mutex<HashMap<UnifiedSamplingKey, <B::Kernels as Kernels<B>>::UnifiedSamplingKernel>>,
}

impl<B: Backend> UnifiedSamplingKernels<B> {
    pub fn new(data_type: DataType) -> Self {
        Self {
            data_type,
            kernels: Mutex::new(HashMap::new()),
        }
    }

    pub fn encode_split(
        &self,
        logits: impl BufferRef<B>,
        output: impl BufferMut<B>,
        seeds: Option<impl BufferRef<B>>,
        bitmask: Option<impl BufferRef<B>>,
        temperature: Option<f32>,
        top_k: Option<u32>,
        top_p: Option<f32>,
        min_p: Option<f32>,
        vocab_size: u32,
        rows: u32,
        threadgroups_per_row: u32,
        sync_scratch_words_per_row: u32,
        command_buffer: &mut Encoder<B>,
    ) -> Result<(), B::Error> {
        let is_stochastic = seeds.is_some();
        let key = UnifiedSamplingKey {
            threadgroups_per_row,
            is_stochastic,
            has_bitmask: bitmask.is_some(),
            has_temperature: temperature.is_some(),
            has_top_k: top_k.is_some(),
            has_top_p: top_p.is_some(),
            has_min_p: min_p.is_some(),
        };

        let mut kernels = self.kernels.lock();
        let kernel = match kernels.entry(key) {
            Entry::Occupied(occupied) => occupied.into_mut(),
            Entry::Vacant(vacant) => {
                let key = vacant.key();
                let kernel = <B::Kernels as Kernels<B>>::UnifiedSamplingKernel::new(
                    command_buffer.context(),
                    self.data_type,
                    key.threadgroups_per_row,
                    key.is_stochastic,
                    key.has_bitmask,
                    key.has_temperature,
                    key.has_top_k,
                    key.has_top_p,
                    key.has_min_p,
                )?;
                vacant.insert(kernel)
            },
        };

        let mut sync_scratch = (threadgroups_per_row > 1)
            .then(|| {
                command_buffer
                    .allocate_constant_from_slice(&vec![0u32; rows as usize * sync_scratch_words_per_row as usize])
            })
            .transpose()?;

        kernel.encode(
            logits,
            output,
            seeds,
            bitmask,
            temperature,
            top_k,
            top_p,
            min_p,
            vocab_size,
            rows,
            sync_scratch.as_mut(),
            command_buffer,
        );
        Ok(())
    }
}

impl<B: Backend> UnifiedSampling<B> for UnifiedSamplingKernels<B> {
    fn new(
        _context: &B::Context,
        data_type: DataType,
    ) -> Result<Self, B::Error> {
        Ok(Self::new(data_type))
    }

    fn encode(
        &self,
        logits: impl BufferRef<B>,
        output: impl BufferMut<B>,
        seeds: Option<impl BufferRef<B>>,
        bitmask: Option<impl BufferRef<B>>,
        temperature: Option<f32>,
        top_k: Option<u32>,
        top_p: Option<f32>,
        min_p: Option<f32>,
        vocab_size: u32,
        rows: u32,
        command_buffer: &mut Encoder<B>,
    ) -> Result<(), B::Error> {
        self.encode_split(
            logits,
            output,
            seeds,
            bitmask,
            temperature,
            top_k,
            top_p,
            min_p,
            vocab_size,
            rows,
            1,
            0,
            command_buffer,
        )
    }
}
