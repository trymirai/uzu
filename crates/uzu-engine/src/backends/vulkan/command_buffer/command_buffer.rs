use std::{
    borrow::Cow,
    ffi::{CStr, CString},
    mem::{replace, take},
    ops::{Deref, DerefMut, Range},
    sync::Arc,
    time::{Duration, Instant},
};

use ash::vk;
use bytemuck::NoUninit;
use futures::channel::oneshot;
use rangemap::RangeSet;

use crate::{
    backends::{
        common::{
            Backend, Buffer, BufferMut, BufferRef, CommandBuffer, CommandBufferCompleted, CommandBufferEncoding,
            CommandBufferExecutable, CommandBufferPending, TimestampSpan,
            allocator::{
                bump::BumpAllocator,
                pool::{PoolAllocation, PoolAllocator},
            },
        },
        vulkan::{
            Error, VkBuffer, VkCommandPool, VkComputePipeline, VkContext, VkDevice, VkDeviceCapabilities, VkHostBuffer,
            VkTimestampRecorder, Vulkan,
        },
    },
    utils::downcast::downcast_ref,
};

const UPLOAD_PAGE_SIZE: usize = 64 * 1024;
// Orthogonal 3D slice budgets keep every `vkQueueSubmit2` well under OS GPU watchdogs (2s WDDM / DRM / KGSL).
const SLICE_MAX_DISPATCHES: u32 = 2048;
const SLICE_MAX_BYTES_DISCRETE: u64 = 32 << 30;
const SLICE_MAX_BYTES_INTEGRATED: u64 = 8 << 30;
const SLICE_FLOPS_PER_CORE_SCALAR: u64 = 16_000_000_000;
const SLICE_FLOPS_PER_CORE_TENSOR: u64 = 128_000_000_000;
pub const UNREPORTED_CORES: u32 = 16;

const SHADER_AND_TRANSFER_STAGES: vk::PipelineStageFlags2 = vk::PipelineStageFlags2::from_raw(
    vk::PipelineStageFlags2::COMPUTE_SHADER.as_raw() | vk::PipelineStageFlags2::ALL_TRANSFER.as_raw(),
);
const SHADER_AND_TRANSFER_ACCESS: vk::AccessFlags2 = vk::AccessFlags2::from_raw(
    vk::AccessFlags2::SHADER_STORAGE_READ.as_raw()
        | vk::AccessFlags2::SHADER_STORAGE_WRITE.as_raw()
        | vk::AccessFlags2::TRANSFER_READ.as_raw()
        | vk::AccessFlags2::TRANSFER_WRITE.as_raw(),
);

pub struct VkCommandBuffer;

impl CommandBuffer for VkCommandBuffer {
    type Backend = Vulkan;

    type Encoding = VkCommandBufferEncoding;
    type Executable = VkCommandBufferExecutable;
    type Pending = VkCommandBufferPending;
    type Completed = VkCommandBufferCompleted;
}

pub struct VkCommandBufferExecutable {
    context: Arc<VkContext>,
    slices: Vec<VkCommandPool>,
    buffers: Vec<Arc<VkBuffer>>,
    uploads: Option<BumpAllocator<PoolAllocation<VkHostBuffer>>>,
    timestamps: Option<VkTimestampRecorder>,
    staging_bytes: usize,
    error: Option<vk::Result>,
}

impl CommandBufferExecutable for VkCommandBufferExecutable {
    type CommandBuffer = VkCommandBuffer;

    fn submit(mut self) -> VkCommandBufferPending {
        let uploads = self.uploads.take().expect("executable owns uploads until submitted");
        let result = self.context.command_queue().submit(
            take(&mut self.slices),
            take(&mut self.buffers),
            uploads,
            self.timestamps.take(),
            self.staging_bytes,
            self.error.take(),
        );
        VkCommandBufferPending {
            result: result.map_err(Error::from),
        }
    }
}

impl Drop for VkCommandBufferExecutable {
    fn drop(&mut self) {
        if !self.slices.is_empty() {
            self.context.command_queue().recycle(take(&mut self.slices));
        }
    }
}

pub struct VkCommandBufferPending {
    result: Result<oneshot::Receiver<Result<VkCommandBufferCompleted, Error>>, Error>,
}

impl CommandBufferPending for VkCommandBufferPending {
    type CommandBuffer = VkCommandBuffer;

    async fn wait_until_completed(self) -> Result<VkCommandBufferCompleted, Error> {
        match self.result {
            Ok(receiver) => receiver.await.expect("vulkan waiter thread exited before completing batch"),
            Err(error) => Err(error),
        }
    }
}

pub struct VkCommandBufferCompleted {
    gpu_execution_time: Option<Duration>,
    timestamps: Box<[TimestampSpan]>,
}

impl VkCommandBufferCompleted {
    pub fn new(
        pools: &[VkCommandPool],
        timestamps: Option<VkTimestampRecorder>,
        device: &VkDevice,
        submitted: Instant,
        completed: Instant,
    ) -> Result<Self, Error> {
        let ticks = pools.iter().map(|pool| pool.timing(device)).collect::<Result<Vec<_>, _>>()?;
        let limits = &device.physical_device.limits;
        let gpu_execution_time =
            ticks.iter().map(|ticks| ticks.map(|[start, end]| limits.timestamp_duration(start, end))).sum();
        let timestamps = match timestamps {
            Some(recorder) => {
                let [_, end_tick] =
                    ticks.last().copied().flatten().expect("timestamp support gives every slice timestamps");
                recorder.resolve(end_tick, submitted, completed)?
            },
            None => Box::default(),
        };
        Ok(Self {
            gpu_execution_time,
            timestamps,
        })
    }
}

impl CommandBufferCompleted for VkCommandBufferCompleted {
    type CommandBuffer = VkCommandBuffer;

    fn gpu_execution_time(&self) -> Option<Duration> {
        self.gpu_execution_time
    }

    fn timestamps(&self) -> &[TimestampSpan] {
        &self.timestamps
    }
}

pub struct VkCommandBufferEncoding {
    context: Arc<VkContext>,
    // The last slice is the one recording.
    slices: Vec<VkCommandPool>,
    buffers: Vec<Arc<VkBuffer>>,
    reads: RangeSet<u64>,
    writes: RangeSet<u64>,
    uploads: BumpAllocator<PoolAllocation<VkHostBuffer>>,
    allocation_pool: Arc<PoolAllocator<Arc<VkBuffer>>>,
    slice_dispatches: u32,
    slice_bytes: u64,
    slice_flops: u64,
    bytes_budget: u64,
    flops_budget: u64,
    debug_label_stack: Vec<Cow<'static, CStr>>,
    timestamps: Option<VkTimestampRecorder>,
    staging_bytes: usize,
    error: Option<vk::Result>,
}

impl VkCommandBufferEncoding {
    pub fn new(
        context: Arc<VkContext>,
        allocation_pool: Arc<PoolAllocator<Arc<VkBuffer>>>,
        name: Option<&str>,
    ) -> Result<Self, Error> {
        let recording = context.command_queue().acquire()?;
        let device = &context.device().physical_device;
        let cores = u64::from(device.gpu_core_count.unwrap_or(UNREPORTED_CORES));
        let per_core = if device.capabilities.intersects(VkDeviceCapabilities::COOPERATIVE_MATRIX) {
            SLICE_FLOPS_PER_CORE_TENSOR
        } else {
            SLICE_FLOPS_PER_CORE_SCALAR
        };
        let bytes_budget = if device.is_discrete() {
            SLICE_MAX_BYTES_DISCRETE
        } else {
            SLICE_MAX_BYTES_INTEGRATED
        };
        let mut encoding = Self {
            slices: vec![recording],
            context,
            buffers: Vec::new(),
            reads: RangeSet::new(),
            writes: RangeSet::new(),
            uploads: BumpAllocator::new(UPLOAD_PAGE_SIZE, 1),
            allocation_pool,
            slice_dispatches: 0,
            slice_bytes: 0,
            slice_flops: 0,
            bytes_budget,
            flops_budget: cores * per_core,
            debug_label_stack: Vec::new(),
            timestamps: None,
            staging_bytes: 0,
            error: None,
        };
        if let Some(name) = name {
            encoding.push_debug_label(Cow::Owned(CString::new(name).expect("debug label contains NUL")));
        }
        Ok(encoding)
    }

    pub fn upload<T: NoUninit>(
        &mut self,
        data: &[T],
    ) -> Option<(Arc<VkBuffer>, Range<u64>)> {
        let size = size_of_val(data);
        if size == 0 {
            return None;
        }
        let allocation =
            self.allocate_constant_from_slice(bytemuck::cast_slice::<T, u8>(data)).expect("Vulkan upload allocation");
        let buffer = allocation.page().page().buffer().clone();
        let start = (allocation.page().range().start + allocation.range().start) as u64;
        assert!(
            (buffer.device_address() + start).is_multiple_of(align_of::<T>() as u64),
            "upload of {size} bytes is not aligned to {}",
            align_of::<T>()
        );
        Some((buffer, start..start + size as u64))
    }

    // Declared by compute-heavy kernels before their dispatches; rotates to a new slice if the FLOP or dispatch budget would trip.
    pub fn declare_work(
        &mut self,
        flops: u64,
    ) {
        self.maybe_split(0, flops);
        self.slice_flops += flops;
    }

    pub fn encode_dispatch(
        &mut self,
        kernel: &'static CStr,
        pipeline: &VkComputePipeline,
        push_constants: &[u8],
        groups: [u32; 3],
        reads: &[Option<(&Arc<VkBuffer>, Range<u64>)>],
        writes: &[Option<(&Arc<VkBuffer>, Range<u64>)>],
    ) {
        let kernel_name = kernel.to_str().expect("kernel names are valid UTF-8");
        let limit = self.context.device().physical_device.limits.max_work_group_count;
        assert!(
            groups.iter().zip(limit).all(|(&count, limit)| count <= limit),
            "{kernel_name}: dispatch of {groups:?} groups exceeds the device limit {limit:?}"
        );
        self.record_access(reads, writes);
        self.begin_span(Cow::Borrowed(kernel), kernel_name);
        let command_buffer = self.command_buffer();
        let device = self.context.device();
        unsafe {
            device.cmd_bind_pipeline(command_buffer, vk::PipelineBindPoint::COMPUTE, pipeline.pipeline());
            if !push_constants.is_empty() {
                device.cmd_push_constants(
                    command_buffer,
                    pipeline.pipeline_layout(),
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    push_constants,
                );
            }
            device.cmd_dispatch(command_buffer, groups[0], groups[1], groups[2]);
        }
        self.end_span();
    }

    fn record_access(
        &mut self,
        reads: &[Option<(&Arc<VkBuffer>, Range<u64>)>],
        writes: &[Option<(&Arc<VkBuffer>, Range<u64>)>],
    ) {
        let addresses = |entry: &Option<(&Arc<VkBuffer>, Range<u64>)>| {
            let (buffer, range) = entry.as_ref()?;
            device_addresses(buffer, range)
        };
        let bytes = reads.iter().chain(writes).filter_map(addresses).map(|r| r.end - r.start).sum();
        self.maybe_split(bytes, 0);
        if reads.iter().chain(writes).filter_map(addresses).any(|range| self.writes.overlaps(&range))
            || writes.iter().filter_map(addresses).any(|range| self.reads.overlaps(&range))
        {
            self.memory_barrier(SHADER_AND_TRANSFER_STAGES, SHADER_AND_TRANSFER_ACCESS);
            self.reads.clear();
            self.writes.clear();
        }
        for range in reads.iter().filter_map(addresses) {
            self.reads.insert(range);
        }
        for range in writes.iter().filter_map(addresses) {
            self.writes.insert(range);
        }
        self.slice_dispatches += 1;
        self.slice_bytes += bytes;
        self.buffers.extend(reads.iter().chain(writes).filter_map(|e| e.as_ref().map(|(b, _)| (*b).clone())));
    }

    fn command_buffer(&self) -> vk::CommandBuffer {
        self.slices.last().expect("encoding owns its command pool until it ends").command_buffer()
    }

    fn begin_span(
        &mut self,
        label: Cow<'static, CStr>,
        name: &str,
    ) {
        self.push_debug_label(label);
        let command_buffer = self.command_buffer();
        if let Some(recorder) = &mut self.timestamps {
            recorder.start(name, command_buffer);
        }
    }

    fn end_span(&mut self) {
        let command_buffer = self.command_buffer();
        if let Some(recorder) = &mut self.timestamps {
            recorder.end(command_buffer);
        }
        self.pop_debug_label();
    }

    fn push_debug_label(
        &mut self,
        name: Cow<'static, CStr>,
    ) {
        if let Some(debug_utils) = &self.context.device().debug_labels {
            let label = vk::DebugUtilsLabelEXT::default().label_name(name.as_ref());
            unsafe { debug_utils.cmd_begin_debug_utils_label(self.command_buffer(), &label) };
            self.debug_label_stack.push(name);
        }
    }

    fn pop_debug_label(&mut self) {
        if let Some(debug_utils) = &self.context.device().debug_labels {
            self.debug_label_stack.pop().expect("debug label stack underflow");
            unsafe { debug_utils.cmd_end_debug_utils_label(self.command_buffer()) };
        }
    }

    fn maybe_split(
        &mut self,
        bytes: u64,
        flops: u64,
    ) {
        if self.slice_dispatches > 0
            && (self.slice_dispatches + 1 > SLICE_MAX_DISPATCHES
                || self.slice_bytes + bytes > self.bytes_budget
                || self.slice_flops + flops > self.flops_budget)
        {
            self.rotate_slice();
        }
    }

    // Emits an end-of-slice memory barrier, ends the slice, acquires a fresh pool,
    // and reopens all active debug labels so labels stay balanced across per-slice `vkQueueSubmit2` boundaries.
    fn rotate_slice(&mut self) {
        let next = match self.context.command_queue().acquire() {
            Ok(pool) => pool,
            Err(error) => {
                self.error.get_or_insert(error);
                return;
            },
        };
        if let Some(debug_utils) = &self.context.device().debug_labels {
            let command_buffer = self.command_buffer();
            for _ in 0..self.debug_label_stack.len() {
                unsafe { debug_utils.cmd_end_debug_utils_label(command_buffer) };
            }
        }
        self.end_slice();
        self.slices.push(next);
        self.reads.clear();
        self.writes.clear();
        self.slice_dispatches = 0;
        self.slice_bytes = 0;
        self.slice_flops = 0;
        if let Some(debug_utils) = &self.context.device().debug_labels {
            let command_buffer = self.command_buffer();
            for name in &self.debug_label_stack {
                let label = vk::DebugUtilsLabelEXT::default().label_name(name.as_ref());
                unsafe { debug_utils.cmd_begin_debug_utils_label(command_buffer, &label) };
            }
        }
    }

    // Ends the recording slice behind a barrier that makes its writes visible to later slices and the host.
    fn end_slice(&mut self) {
        self.memory_barrier(
            SHADER_AND_TRANSFER_STAGES | vk::PipelineStageFlags2::HOST,
            SHADER_AND_TRANSFER_ACCESS | vk::AccessFlags2::HOST_READ,
        );
        let recording = self.slices.last().expect("encoding owns its command pool until it ends");
        if let Err(error) = recording.end(self.context.device()) {
            self.error.get_or_insert(error);
        }
    }

    fn memory_barrier(
        &self,
        dst_stage_mask: vk::PipelineStageFlags2,
        dst_access_mask: vk::AccessFlags2,
    ) {
        let barriers = [vk::MemoryBarrier2::default()
            .src_stage_mask(SHADER_AND_TRANSFER_STAGES)
            .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE | vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(dst_stage_mask)
            .dst_access_mask(dst_access_mask)];
        let dependency = vk::DependencyInfo::default().memory_barriers(&barriers);
        unsafe { self.context.device().cmd_pipeline_barrier2(self.command_buffer(), &dependency) };
    }
}

impl Drop for VkCommandBufferEncoding {
    fn drop(&mut self) {
        if !self.slices.is_empty() {
            self.context.command_queue().recycle(take(&mut self.slices));
        }
    }
}

impl CommandBufferEncoding for VkCommandBufferEncoding {
    type CommandBuffer = VkCommandBuffer;

    fn context(&self) -> &VkContext {
        &self.context
    }

    fn allocate_constant(
        &mut self,
        size: usize,
    ) -> Result<<Vulkan as Backend>::ConstantBuffer, Error> {
        let alignment = usize::min(size, 64).next_power_of_two();
        self.uploads.allocate(size, alignment, |size| {
            self.context.constant_pool().allocate(size, |size| VkHostBuffer::upload(&self.context, size))
        })
    }

    fn allocate_scratch(
        &mut self,
        size: usize,
    ) -> Result<<Vulkan as Backend>::ScratchBuffer, Error> {
        self.allocation_pool.allocate(size, |size| VkBuffer::new(&self.context, size))
    }

    fn encode_copy(
        &mut self,
        src: impl BufferRef<Backend = Vulkan>,
        dst: impl BufferMut<Backend = Vulkan>,
    ) {
        let (source, source_range) = src.parts();
        // Host staging memory stays alive until the batch completes, so the queue's staging budget covers it.
        let staging = downcast_ref::<VkHostBuffer>(source).is_some();
        let (destination, destination_range) = dst.parts();
        assert_eq!(source_range.iter().len(), destination_range.iter().len(), "copy ranges differ in size");
        let (source, source_range) = VkBuffer::resolve(source, source_range);
        let (destination, destination_range) = VkBuffer::resolve(destination, destination_range);
        let (Some(from), Some(to)) =
            (device_addresses(source, &source_range), device_addresses(destination, &destination_range))
        else {
            return;
        };
        assert!(from.end <= to.start || to.end <= from.start, "copy ranges overlap within the same buffer");
        let size = source_range.end - source_range.start;
        if staging {
            self.staging_bytes += size as usize;
        }
        self.record_access(&[Some((source, source_range.clone()))], &[Some((destination, destination_range.clone()))]);
        let region =
            vk::BufferCopy::default().src_offset(source_range.start).dst_offset(destination_range.start).size(size);
        unsafe {
            self.context.device().cmd_copy_buffer(
                self.command_buffer(),
                source.buffer(),
                destination.buffer(),
                &[region],
            );
        }
    }

    fn encode_fill(
        &mut self,
        dst: impl BufferMut<Backend = Vulkan>,
        value: u8,
    ) {
        let (destination, range) = dst.parts();
        let (destination, range) = VkBuffer::resolve(destination, range);
        if device_addresses(destination, &range).is_none() {
            return;
        }
        assert!(
            range.start.is_multiple_of(4) && range.end.is_multiple_of(4),
            "fill range {range:?} is not 4-byte aligned"
        );
        let size = range.end - range.start;
        self.record_access(&[], &[Some((destination, range.clone()))]);
        unsafe {
            self.context.device().cmd_fill_buffer(
                self.command_buffer(),
                destination.buffer(),
                range.start,
                size,
                u32::from_ne_bytes([value; 4]),
            );
        }
    }

    fn debug_group(
        &mut self,
        name: &str,
    ) -> VkDebugGroupSpan<'_> {
        let label = CString::new(name).expect("debug label contains NUL");
        self.begin_span(Cow::Owned(label), name);
        VkDebugGroupSpan {
            encoding: self,
        }
    }

    fn debug_point(
        &mut self,
        name: &str,
    ) {
        if let Some(debug_utils) = &self.context.device().debug_labels {
            let name = CString::new(name).expect("debug label contains NUL");
            let label = vk::DebugUtilsLabelEXT::default().label_name(name.as_c_str());
            unsafe { debug_utils.cmd_insert_debug_utils_label(self.command_buffer(), &label) };
        }
    }

    fn with_timestamps(mut self) -> Self {
        if self.context.device().physical_device.limits.supports_timestamps() {
            self.timestamps = Some(VkTimestampRecorder::new(self.context.device().clone()));
        }
        self
    }

    fn end_encoding(mut self) -> VkCommandBufferExecutable {
        assert!(self.uploads.is_done(), "attempted to end encoding while constants are still alive");
        while !self.debug_label_stack.is_empty() {
            self.pop_debug_label();
        }
        self.end_slice();
        VkCommandBufferExecutable {
            context: self.context.clone(),
            slices: take(&mut self.slices),
            buffers: take(&mut self.buffers),
            uploads: Some(replace(&mut self.uploads, BumpAllocator::new(UPLOAD_PAGE_SIZE, 1))),
            timestamps: self.timestamps.take(),
            staging_bytes: self.staging_bytes,
            error: self.error.take(),
        }
    }
}

fn device_addresses(
    buffer: &Arc<VkBuffer>,
    range: &Range<u64>,
) -> Option<Range<u64>> {
    assert!(
        range.start <= range.end && range.end <= buffer.size() as u64,
        "buffer range {range:?} is reversed or exceeds a buffer of {} bytes",
        buffer.size()
    );
    (!range.is_empty()).then(|| buffer.device_address() + range.start..buffer.device_address() + range.end)
}

pub struct VkDebugGroupSpan<'a> {
    encoding: &'a mut VkCommandBufferEncoding,
}

impl Deref for VkDebugGroupSpan<'_> {
    type Target = VkCommandBufferEncoding;

    fn deref(&self) -> &Self::Target {
        self.encoding
    }
}

impl DerefMut for VkDebugGroupSpan<'_> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.encoding
    }
}

impl Drop for VkDebugGroupSpan<'_> {
    fn drop(&mut self) {
        self.encoding.end_span();
    }
}
