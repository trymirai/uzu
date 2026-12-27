use std::{
    os::raw::c_void,
    ptr::NonNull,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
};

use crate::backends::common::{Backend, Buffer, CpuBuffer, GlobalGpuBuffer, GpuBuffer};

#[derive(Debug)]
struct RetainedBufferInner<T> {
    buffer: T,
    last_command_buffer_id: AtomicU64,
}

#[derive(Debug)]
pub struct RetainedBuffer<T> {
    inner: Arc<RetainedBufferInner<T>>,
}

#[derive(Debug)]
pub struct RetainedBufferPool<T> {
    command_buffer_id: u64,
    buffers: Vec<Arc<RetainedBufferInner<T>>>,
}

impl<T> RetainedBufferPool<T> {
    pub fn new(command_buffer_id: u64) -> Self {
        Self {
            command_buffer_id,
            buffers: Vec::new(),
        }
    }

    pub fn retain(
        &mut self,
        buffer: &RetainedBuffer<T>,
    ) {
        if buffer.inner.last_command_buffer_id.load(Ordering::Relaxed) != self.command_buffer_id {
            buffer.inner.last_command_buffer_id.store(self.command_buffer_id, Ordering::Relaxed);
            self.buffers.push(Arc::clone(&buffer.inner));
        }
    }
}

impl<T> RetainedBuffer<T> {
    pub fn new(buffer: T) -> Self {
        Self {
            inner: Arc::new(RetainedBufferInner {
                buffer,
                last_command_buffer_id: AtomicU64::new(0),
            }),
        }
    }

    pub fn inner(&self) -> &T {
        &self.inner.buffer
    }
}

impl<B, T: Buffer<B>> Buffer<B> for RetainedBuffer<T> {
    fn size(&self) -> usize {
        self.inner().size()
    }
}

impl<B, T: GpuBuffer<B>> GpuBuffer<B> for RetainedBuffer<T> {}

impl<B, T: CpuBuffer<B>> CpuBuffer<B> for RetainedBuffer<T> {
    fn cpu_ptr(&self) -> NonNull<c_void> {
        self.inner().cpu_ptr()
    }
}

impl<B: Backend, T: GpuBuffer<B>> GlobalGpuBuffer<B> for RetainedBuffer<T> {}
