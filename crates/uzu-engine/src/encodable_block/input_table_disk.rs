use std::io;

use crate::{
    backends::common::{
        Backend, BufferMut, CommandBufferEncoding, CpuBuffer, Kernels,
        gpu_types::{
            embedding::EmbeddingTableKind, quantization::QuantizationMode, quantization_method::QuantizationMethod,
        },
        kernel::{
            InputEmbeddingLookupKernel,
            matmul::{QuantParams, QuantParamsLayout},
        },
    },
    config::weight_matrix::{AnyWeightMatrixSpec, Layout, int_spec::IntSpec},
    data_type::DataType,
    encodable_block::{
        embedding::{EmbeddingError, PendingInputRows},
        embedding_table_disk::EmbeddingTableDisk,
    },
    safetensors::ParameterTree,
};

/// A plain integer input table whose rows are read from disk once the token ids are on the CPU.
pub struct InputTableDisk<B: Backend> {
    /// Codes, scales and zero points.
    tensors: [EmbeddingTableDisk; 3],
    lookup: <B::Kernels as Kernels<B>>::InputEmbeddingLookupKernel,
    model_dim: u32,
}

impl<B: Backend> InputTableDisk<B> {
    /// `None` if the table isn't a 4 or 8 bit integer table with zero points.
    pub fn load(
        vocab_size: u32,
        model_dim: u32,
        data_type: DataType,
        tree: &ParameterTree<'_, B>,
        context: &B::Context,
    ) -> Result<Option<Self>, EmbeddingError<B>> {
        let AnyWeightMatrixSpec::IntSpec(IntSpec {
            bits: bits @ (4 | 8),
            group_size,
            is_symmetric: false,
            layout: Layout::InputOutput,
            ..
        }) = tree.metadata("spec")?
        else {
            return Ok(None);
        };
        let mode = QuantizationMode::from_unsigned_bits(bits).unwrap();
        let params = QuantParams::new(QuantParamsLayout::OutputGroup, vocab_size, model_dim.div_ceil(group_size));
        let load = |name, shape, data_type| EmbeddingTableDisk::load(name, shape, data_type, tree);
        Ok(Some(Self {
            tensors: [
                load("weights", [vocab_size, model_dim / mode.packing_divisor()], mode.storage_type())?,
                load("scales", params.scale_shape(), data_type)?,
                load("zero_points", params.zero_point_shape(mode), mode.storage_type())?,
            ],
            lookup: <B::Kernels as Kernels<B>>::InputEmbeddingLookupKernel::new(
                context,
                data_type,
                EmbeddingTableKind::Quantized,
                Some(group_size),
                Some(mode),
                Some(QuantizationMethod::ScaleZeroPoint),
                0,
                false,
                true,
            )
            .map_err(EmbeddingError::BackendError)?,
            model_dim,
        }))
    }

    pub fn encode_lookup(
        &self,
        output: impl BufferMut<B>,
        batch_dim: u32,
        scale: f32,
        command_buffer: &mut B::Encoder,
    ) -> Result<PendingInputRows<B>, B::Error> {
        let row_indices = command_buffer.allocate_constant_from_slice(&(0..batch_dim).collect::<Box<[_]>>())?;
        let [codes, scales, zero_points] = self
            .tensors
            .each_ref()
            .map(|tensor| command_buffer.allocate_constant(batch_dim as usize * tensor.row_size()));
        let (codes, scales, zero_points) = (codes?, scales?, zero_points?);
        self.lookup.encode(
            &row_indices,
            None::<&B::GlobalGpuBuffer>,
            &codes,
            Some(&scales),
            Some(&zero_points),
            None::<&B::GlobalGpuBuffer>,
            None::<&B::GlobalGpuBuffer>,
            None::<&B::GlobalGpuBuffer>,
            None::<&B::GlobalGpuBuffer>,
            None::<&B::GlobalGpuBuffer>,
            output,
            batch_dim,
            batch_dim,
            0,
            0,
            self.model_dim,
            scale,
            command_buffer,
        );
        Ok(PendingInputRows([codes, scales, zero_points]))
    }

    pub fn read_rows(
        &self,
        rows: PendingInputRows<B>,
        token_ids: &[u32],
    ) -> io::Result<()> {
        let reads = self.tensors.each_ref().map(|tensor| tensor.start_lookup(token_ids, None));
        for (mut buffer, read) in rows.0.into_iter().zip(reads) {
            let bytes = read.finish()?;
            buffer.as_slice_mut::<u8>()[..bytes.len()].copy_from_slice(&bytes);
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "../../unit/encodable_block/input_table_disk_test.rs"]
mod tests;
