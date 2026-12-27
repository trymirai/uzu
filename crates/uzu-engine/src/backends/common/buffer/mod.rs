use std::{os::raw::c_void, ptr::NonNull, range::Range};

use bytemuck::{AnyBitPattern, NoUninit};

use crate::{
    backends::common::{BufferMut, BufferRef},
    utils::as_any::AsAny,
};

pub mod global;
#[cfg(any(backend = "metal", backend = "cpu"))]
pub mod retained;
pub mod sparse;

pub mod reference;

pub trait Buffer<B>: AsAny + Send + Sync + Unpin {
    fn size(&self) -> usize;
}

pub trait GpuBuffer<B>: Buffer<B> {}

// TODO: revisit as_slice/copy bounds and remove horrible unsafe metal kernel argument copyin hack
pub trait CpuBuffer<B>: Buffer<B> {
    fn cpu_ptr(&self) -> NonNull<c_void>;

    fn as_slice<T: AnyBitPattern>(&self) -> &[T] {
        let bytes = unsafe { std::slice::from_raw_parts(self.cpu_ptr().as_ptr().cast::<u8>(), self.size()) };
        bytemuck::cast_slice(bytes)
    }

    fn as_slice_mut<T: NoUninit + AnyBitPattern>(&mut self) -> &mut [T] {
        let bytes = unsafe { std::slice::from_raw_parts_mut(self.cpu_ptr().as_ptr().cast::<u8>(), self.size()) };
        bytemuck::cast_slice_mut(bytes)
    }

    fn copyin(
        &mut self,
        data: &[impl NoUninit + AnyBitPattern],
    ) {
        self.as_slice_mut().copy_from_slice(data);
    }

    fn copyout<T: AnyBitPattern>(&self) -> Vec<T> {
        self.as_slice().to_vec()
    }
}

impl<B, T: GpuBuffer<B> + ?Sized> BufferRef<B> for &T {
    type Buffer = T;

    fn size(&self) -> usize {
        Buffer::<B>::size(*self)
    }

    fn parts<'a>(self) -> (&'a T, Range<usize>)
    where
        Self: 'a,
    {
        (self, (0..self.size()).into())
    }
}

impl<B, T: GpuBuffer<B> + ?Sized> BufferMut<B> for &mut T {
    type Buffer = T;

    fn size(&self) -> usize {
        Buffer::<B>::size(&**self)
    }

    fn parts<'a>(self) -> (&'a T, Range<usize>)
    where
        Self: 'a,
    {
        (self, (0..self.size()).into())
    }

    fn reborrow(&mut self) -> impl BufferMut<B, Buffer = T> {
        &mut **self
    }

    fn as_ref(&self) -> impl BufferRef<B, Buffer = T> {
        &**self
    }
}
