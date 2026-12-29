use std::{
    os::raw::c_void,
    ptr::NonNull,
    sync::Arc,
    time::{Duration, Instant},
};

use futures::channel::oneshot;

use crate::{
    backends::{
        common::{
            Backend, BufferMut, BufferRef, CommandBuffer, CommandBufferCompleted, CommandBufferEncoding,
            CommandBufferExecutable, CommandBufferPending, GpuBuffer, RetainedBufferPool, TimestampSpan,
            allocator::bump::BumpAllocator,
        },
        cpu::{
            Cpu,
            buffer::{CpuBufferExt, dense::CpuDenseBuffer},
            context::CpuContext,
            error::CpuError,
        },
    },
    utils::pointers::{SendPtr, SendPtrMut},
};

pub struct CpuCommandBuffer;

impl CommandBuffer<Cpu> for CpuCommandBuffer {
    type Encoding = CpuCommandBufferEncoding;
    type Executable = CpuCommandBufferExecutable;
    type Pending = CpuCommandBufferPending;
    type Completed = CpuCommandBufferCompleted;
}

pub struct CpuCommandBufferEncoding {
    commands: Vec<Box<dyn FnOnce() + Send>>,
    constant_allocator: BumpAllocator<CpuDenseBuffer>,
    allocation_pool: Arc<<Cpu as Backend>::AllocationPool>,
    retained_buffers: RetainedBufferPool<CpuDenseBuffer>,
    context: Arc<CpuContext>,
}

impl CpuCommandBufferEncoding {
    pub fn new(
        context: Arc<CpuContext>,
        constant_allocator: BumpAllocator<CpuDenseBuffer>,
        allocation_pool: Arc<<Cpu as Backend>::AllocationPool>,
    ) -> CpuCommandBufferEncoding {
        let retained_buffers = RetainedBufferPool::new(context.next_command_buffer_id());
        CpuCommandBufferEncoding {
            commands: Vec::new(),
            constant_allocator,
            allocation_pool,
            retained_buffers,
            context,
        }
    }

    pub(super) fn retain_and_address(
        &mut self,
        buffer: &(impl GpuBuffer<Cpu> + ?Sized),
    ) -> NonNull<c_void> {
        buffer.cpu_address_and_retain(&mut self.retained_buffers)
    }

    pub fn push_command(
        &mut self,
        command: impl FnOnce() + Send + 'static,
    ) {
        self.commands.push(Box::new(command))
    }
}

impl CommandBufferEncoding<Cpu> for CpuCommandBufferEncoding {
    fn context(&self) -> &CpuContext {
        &self.context
    }

    fn allocate_constant(
        &mut self,
        size: usize,
    ) -> Result<<Cpu as Backend>::ConstantBuffer, CpuError> {
        let alignment = usize::min(size, 64).next_power_of_two();
        self.constant_allocator.allocate(size, alignment, |size| Ok(CpuDenseBuffer::new(size)))
    }

    fn allocate_scratch(
        &mut self,
        size: usize,
    ) -> Result<<Cpu as Backend>::ScratchBuffer, CpuError> {
        self.allocation_pool.allocate(size, |size| Ok(CpuDenseBuffer::new(size)))
    }

    fn encode_copy(
        &mut self,
        src: impl BufferRef<Cpu>,
        dst: impl BufferMut<Cpu>,
    ) {
        let (src, src_range) = src.parts();
        let (dst, dst_range) = dst.parts();
        assert_eq!(src_range.iter().len(), dst_range.iter().len());

        let src_ptr = SendPtr(unsafe { self.retain_and_address(src).as_ptr().cast::<u8>().add(src_range.start) });
        let dst_ptr = SendPtrMut(unsafe { self.retain_and_address(dst).as_ptr().cast::<u8>().add(dst_range.start) });

        self.push_command(move || unsafe {
            std::ptr::copy(src_ptr.as_ptr(), dst_ptr.as_ptr(), src_range.iter().len());
        });
    }

    fn encode_fill(
        &mut self,
        dst: impl BufferMut<Cpu>,
        value: u8,
    ) {
        let (dst, range) = dst.parts();
        let size = range.iter().len();
        let dst = SendPtrMut(unsafe { self.retain_and_address(dst).as_ptr().cast::<u8>().add(range.start) });
        self.push_command(move || unsafe {
            dst.as_ptr().write_bytes(value, size);
        });
    }

    fn debug_group(
        &mut self,
        _name: &str,
    ) -> <Cpu as Backend>::DebugGroupSpan<'_> {
        self
    }

    fn debug_point(
        &mut self,
        _name: &str,
    ) {
    }

    fn with_timestamps(self) -> Self {
        unimplemented!()
    }

    fn end_encoding(self) -> CpuCommandBufferExecutable {
        assert!(self.constant_allocator.is_done(), "attempted to end encoding while constants are still alive");
        CpuCommandBufferExecutable {
            commands: self.commands,
            constant_allocator: self.constant_allocator,
            allocation_pool: self.allocation_pool,
            retained_buffers: self.retained_buffers,
            context: self.context,
        }
    }
}

pub struct CpuCommandBufferExecutable {
    commands: Vec<Box<dyn FnOnce() + Send>>,
    constant_allocator: BumpAllocator<CpuDenseBuffer>,
    allocation_pool: Arc<<Cpu as Backend>::AllocationPool>,
    retained_buffers: RetainedBufferPool<CpuDenseBuffer>,
    context: Arc<CpuContext>,
}

impl CommandBufferExecutable<Cpu> for CpuCommandBufferExecutable {
    fn submit(self) -> CpuCommandBufferPending {
        let (return_sender, return_receiver) = oneshot::channel();
        let allocation_pool = self.allocation_pool.clone();

        self.context
            .command_queue
            .send(Box::new(move || {
                let start = Instant::now();

                for command in self.commands {
                    command()
                }

                let gpu_execution_time = start.elapsed();

                let completed = CpuCommandBufferCompleted {
                    gpu_execution_time,
                    _allocation_pool: self.allocation_pool,
                };

                let _ = return_sender.send(completed);
                drop(self.constant_allocator);
                drop(self.retained_buffers);
            }))
            .unwrap();

        CpuCommandBufferPending {
            return_receiver,
            _allocation_pool: allocation_pool,
        }
    }
}

pub struct CpuCommandBufferPending {
    return_receiver: oneshot::Receiver<CpuCommandBufferCompleted>,
    _allocation_pool: Arc<<Cpu as Backend>::AllocationPool>,
}

impl CommandBufferPending<Cpu> for CpuCommandBufferPending {
    async fn wait_until_completed(self) -> Result<CpuCommandBufferCompleted, CpuError> {
        self.return_receiver.await.map_err(|_| CpuError::CommandBufferExecutionFailed)
    }
}

pub struct CpuCommandBufferCompleted {
    gpu_execution_time: Duration,
    _allocation_pool: Arc<<Cpu as Backend>::AllocationPool>,
}

impl CommandBufferCompleted<Cpu> for CpuCommandBufferCompleted {
    fn gpu_execution_time(&self) -> Option<Duration> {
        Some(self.gpu_execution_time)
    }

    fn timestamps(&self) -> &[TimestampSpan] {
        unimplemented!()
    }
}
