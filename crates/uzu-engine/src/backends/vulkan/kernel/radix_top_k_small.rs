use crate::{
    backends::{
        common::{
            BufferMut, BufferRef, CommandBufferEncoding,
            kernel::radix_top_k_small::{MAX_K, RadixTopKSmall},
        },
        vulkan::{
            Error, VkCommandBufferEncoding, VkContext, Vulkan,
            gpu_types::constants::{RADIX_TOP_K_BUCKETS, RADIX_TOP_K_MAX_K, RADIX_TOP_K_PASSES},
            kernel::{
                RadixTopKSmallCollectVulkanKernel, RadixTopKSmallPassVulkanKernel, RadixTopKSmallSortVulkanKernel,
            },
        },
    },
    data_type::DataType,
};

const _: () = assert!(RADIX_TOP_K_MAX_K == MAX_K);

const COLUMNS_PER_PARTITION: u32 = 8192;

pub struct VkRadixTopKSmall {
    pass: RadixTopKSmallPassVulkanKernel,
    collect: RadixTopKSmallCollectVulkanKernel,
    sort: [[RadixTopKSmallSortVulkanKernel; 2]; 2],
}

impl VkRadixTopKSmall {
    pub fn encode_optional(
        &self,
        input: impl BufferRef<Backend = Vulkan>,
        output_ids: impl BufferMut<Backend = Vulkan>,
        output_scores: Option<impl BufferMut<Backend = Vulkan>>,
        rows: u32,
        columns: u32,
        k: u32,
        sorted: bool,
        command_buffer: &mut VkCommandBufferEncoding,
    ) -> Result<(), Error> {
        assert!(rows > 0 && columns > 0 && k > 0 && k <= MAX_K && k <= columns);
        let partitions = columns.div_ceil(COLUMNS_PER_PARTITION);
        let mut histograms = command_buffer
            .allocate_scratch_for_shape(&[rows, RADIX_TOP_K_PASSES, RADIX_TOP_K_BUCKETS], DataType::U32)?;
        let mut counts = command_buffer.allocate_scratch_for_shape(&[rows], DataType::U32)?;
        let mut keys = command_buffer.allocate_scratch_for_shape(&[rows, k, 2], DataType::U32)?;
        command_buffer.encode_fill(&mut histograms, 0);
        command_buffer.encode_fill(&mut counts, 0);
        for pass in 0..RADIX_TOP_K_PASSES {
            self.pass.encode(input, &mut histograms, rows, k, pass, columns, partitions, command_buffer);
        }
        self.collect.encode(input, &histograms, &mut counts, &mut keys, rows, k, columns, partitions, command_buffer);
        self.sort[usize::from(sorted)][usize::from(output_scores.is_some())].encode(
            &keys,
            output_ids,
            output_scores,
            rows,
            k,
            command_buffer,
        );
        Ok(())
    }
}

impl RadixTopKSmall for VkRadixTopKSmall {
    type Backend = Vulkan;

    fn new(context: &VkContext) -> Result<Self, Error> {
        Ok(Self {
            pass: RadixTopKSmallPassVulkanKernel::new(context)?,
            collect: RadixTopKSmallCollectVulkanKernel::new(context)?,
            sort: [
                [
                    RadixTopKSmallSortVulkanKernel::new(context, false, false)?,
                    RadixTopKSmallSortVulkanKernel::new(context, false, true)?,
                ],
                [
                    RadixTopKSmallSortVulkanKernel::new(context, true, false)?,
                    RadixTopKSmallSortVulkanKernel::new(context, true, true)?,
                ],
            ],
        })
    }

    fn encode(
        &self,
        input: impl BufferRef<Backend = Vulkan>,
        output_ids: impl BufferMut<Backend = Vulkan>,
        output_scores: impl BufferMut<Backend = Vulkan>,
        rows: u32,
        columns: u32,
        k: u32,
        sorted: bool,
        command_buffer: &mut VkCommandBufferEncoding,
    ) -> Result<(), Error> {
        self.encode_optional(input, output_ids, Some(output_scores), rows, columns, k, sorted, command_buffer)
    }
}
