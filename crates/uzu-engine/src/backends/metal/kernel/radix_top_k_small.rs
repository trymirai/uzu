use std::sync::OnceLock;

use crate::{
    backends::{
        common::{
            Backend, BufferMut, BufferRef, CommandBufferEncoding,
            kernel::radix_top_k_small::{MAX_K, RadixTopKSmall},
        },
        metal::{
            Metal, command_buffer::MetalCommandBufferEncoding, context::MetalContext, error::MetalError,
            kernel::RadixTopKSmallMetalKernel,
        },
    },
    data_type::DataType,
};

pub struct MetalRadixTopKSmall {
    kernels: [[OnceLock<RadixTopKSmallMetalKernel>; 2]; 2],
    slice_kernel: RadixTopKSmallMetalKernel,
}

impl RadixTopKSmall for MetalRadixTopKSmall {
    type Backend = Metal;

    fn new(context: &MetalContext) -> Result<Self, MetalError> {
        let kernels: [[OnceLock<_>; 2]; 2] = Default::default();
        kernels[0][1].set(RadixTopKSmallMetalKernel::new(context, DataType::BF16, true, true, false, false)?).ok();
        kernels[1][1].set(RadixTopKSmallMetalKernel::new(context, DataType::BF16, true, true, false, true)?).ok();
        Ok(Self {
            kernels,
            slice_kernel: RadixTopKSmallMetalKernel::new(context, DataType::BF16, false, false, true, false)?,
        })
    }

    fn encode(
        &self,
        input: impl BufferRef<Backend = Metal>,
        output_ids: impl BufferMut<Backend = Metal>,
        output_scores: impl BufferMut<Backend = Metal>,
        rows: u32,
        columns: u32,
        k: u32,
        sorted: bool,
        command_buffer: &mut MetalCommandBufferEncoding,
    ) -> Result<(), MetalError> {
        assert!(rows > 0 && columns > 0 && k > 0 && k <= MAX_K && k <= columns);
        let context = command_buffer.context.clone();
        // Two threadgroups per core, clamped to 8..=16 slices per row (the merge grows past 16, small GPUs collapse below 8),
        // each slice >= 2 * k columns.
        let cores = context.gpu_core_count;
        let slices = (2 * (cores / rows)).clamp(8, 16).min(columns / (2 * k)).max(1);
        let kernel = |map_ids: bool| {
            self.kernels[usize::from(map_ids)][usize::from(sorted)].get_or_init(|| {
                RadixTopKSmallMetalKernel::new(&context, DataType::BF16, sorted, true, false, map_ids)
                    .expect("Failed to create radix top-k kernel")
            })
        };
        if slices == 1 {
            kernel(false).encode(
                input,
                output_ids,
                Some(output_scores),
                rows,
                columns,
                k,
                None::<&mut <Metal as Backend>::ScratchBuffer>,
                None::<&<Metal as Backend>::ScratchBuffer>,
                1,
                command_buffer,
            );
            return Ok(());
        }
        let mut ids = command_buffer.allocate_scratch_for_shape(&[rows * slices, k], DataType::U32)?;
        let mut values = command_buffer.allocate_scratch_for_shape(&[rows * slices, k], DataType::BF16)?;
        self.slice_kernel.encode(
            input,
            &mut ids,
            None::<&mut <Metal as Backend>::ScratchBuffer>,
            rows,
            columns,
            k,
            Some(&mut values),
            None::<&<Metal as Backend>::ScratchBuffer>,
            slices,
            command_buffer,
        );
        kernel(true).encode(
            &values,
            output_ids,
            Some(output_scores),
            rows,
            slices * k,
            k,
            None::<&mut <Metal as Backend>::ScratchBuffer>,
            Some(&ids),
            1,
            command_buffer,
        );
        Ok(())
    }
}
