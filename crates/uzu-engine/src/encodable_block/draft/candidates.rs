use crate::{
    backends::common::{
        Backend, BufferRef, CommandBufferEncoding, Context, Kernels, kernel::radix_top_k_small::RadixTopKSmall,
    },
    data_type::DataType,
    encodable_block::draft::common::DATA_TYPE,
    utils::size_for_shape::size_for_shape,
};

/// The draft's top tokens per lookahead row, best first.
pub struct DraftCandidates<B: Backend> {
    pub ids: B::GlobalGpuBuffer,
    pub logits: B::ScratchBuffer,
    pool_size: usize,
}

impl<B: Backend> DraftCandidates<B> {
    pub fn encode(
        top_k: &<B::Kernels as Kernels<B>>::RadixTopKSmall,
        draft_logits: impl BufferRef<B>,
        rows: u32,
        vocab_size: u32,
        pool_size: u32,
        command_buffer: &mut B::Encoder,
    ) -> Result<Self, B::Error> {
        assert!(
            draft_logits.size() >= size_for_shape(&[rows, vocab_size], DATA_TYPE),
            "draft logits do not cover the lookahead rows"
        );
        let shape = [rows, pool_size];
        let mut ids = command_buffer.context().create_buffer_gpu(size_for_shape(&shape, DataType::U32))?;
        let mut logits = command_buffer.allocate_scratch_for_shape(&shape, DataType::F32)?;
        top_k.encode(draft_logits, &mut ids, &mut logits, rows, vocab_size, pool_size, true, command_buffer)?;
        Ok(Self {
            ids,
            logits,
            pool_size: pool_size as usize,
        })
    }

    /// Top-1 chain under `root` plus runner-ups at the first depths; call once the draft completed.
    pub async fn guess(
        &self,
        context: &B::Context,
        root: u32,
        budget: usize,
    ) -> Result<(Vec<u32>, Vec<i32>), B::Error> {
        let ids = context.copyout::<u32>(&self.ids).await?;
        let (mut tokens, mut parents) = (vec![root], vec![-1]);
        let mut parent = 0;
        for (row, width) in ids.chunks(self.pool_size).zip([3, 2, 1, 1]) {
            let start = tokens.len();
            tokens.extend(row.iter().take(width));
            parents.resize(tokens.len(), parent);
            parent = start as i32;
        }
        tokens.truncate(budget);
        parents.truncate(budget);
        Ok((tokens, parents))
    }
}
