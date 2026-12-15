use std::{
    ops::{Bound, RangeBounds},
    range::Range,
};

use crate::backends::common::GpuBuffer;

// TODO: I'm not a big fan of this implementation. The implementation can be
// clean when BufferRef is on T but then &(impl BufferRef + ?Sized) everywhere
// it's used is much worse than a slightly messy trait system

pub trait BufferRef<B>: Copy + Send {
    type Buffer: GpuBuffer<B> + ?Sized;

    fn size(&self) -> usize;

    fn parts<'a>(self) -> (&'a Self::Buffer, Range<usize>)
    where
        Self: 'a;

    fn subrange<'a>(
        self,
        range: impl RangeBounds<usize>,
    ) -> Subbuffer<'a, Self::Buffer, false>
    where
        Self: 'a,
    {
        let (buffer, buffer_range) = self.parts();
        Subbuffer {
            buffer,
            range: subrange(buffer_range, range),
        }
    }
}

pub trait BufferMut<B>: Sized + Send {
    type Buffer: GpuBuffer<B> + ?Sized;

    fn size(&self) -> usize;

    fn parts<'a>(self) -> (&'a Self::Buffer, Range<usize>)
    where
        Self: 'a;

    fn reborrow(&mut self) -> impl BufferMut<B, Buffer = Self::Buffer>;

    fn as_ref(&self) -> impl BufferRef<B, Buffer = Self::Buffer>;

    fn subrange_mut<'a>(
        self,
        range: impl RangeBounds<usize>,
    ) -> Subbuffer<'a, Self::Buffer, true>
    where
        Self: 'a,
    {
        let (buffer, buffer_range) = self.parts();
        Subbuffer {
            buffer,
            range: subrange(buffer_range, range),
        }
    }

    fn split_at<'a>(
        self,
        byte_offset: usize,
    ) -> (Subbuffer<'a, Self::Buffer, true>, Subbuffer<'a, Self::Buffer, true>)
    where
        Self: 'a,
    {
        let (buffer, range) = self.parts();
        assert!(byte_offset <= range.iter().len(), "split offset exceeds buffer range size");
        let split = range.start + byte_offset;
        (
            Subbuffer {
                buffer,
                range: (range.start..split).into(),
            },
            Subbuffer {
                buffer,
                range: (split..range.end).into(),
            },
        )
    }
}

pub struct Subbuffer<'a, T: ?Sized, const MUTABLE: bool> {
    buffer: &'a T,
    range: Range<usize>,
}

impl<T: ?Sized> Clone for Subbuffer<'_, T, false> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T: ?Sized> Copy for Subbuffer<'_, T, false> {}

impl<B, T: GpuBuffer<B> + ?Sized> BufferRef<B> for Subbuffer<'_, T, false> {
    type Buffer = T;

    fn size(&self) -> usize {
        self.range.iter().len()
    }

    fn parts<'a>(self) -> (&'a T, Range<usize>)
    where
        Self: 'a,
    {
        (self.buffer, self.range)
    }
}

impl<B, T: GpuBuffer<B> + ?Sized> BufferMut<B> for Subbuffer<'_, T, true> {
    type Buffer = T;

    fn size(&self) -> usize {
        self.range.iter().len()
    }

    fn parts<'a>(self) -> (&'a T, Range<usize>)
    where
        Self: 'a,
    {
        (self.buffer, self.range)
    }

    fn reborrow(&mut self) -> impl BufferMut<B, Buffer = T> {
        Subbuffer::<_, true> {
            buffer: self.buffer,
            range: self.range,
        }
    }

    fn as_ref(&self) -> impl BufferRef<B, Buffer = T> {
        Subbuffer::<_, false> {
            buffer: self.buffer,
            range: self.range,
        }
    }
}

pub fn subrange(
    buffer_range: Range<usize>,
    subrange: impl RangeBounds<usize>,
) -> Range<usize> {
    let start = match subrange.start_bound() {
        Bound::Included(&start) => start,
        Bound::Excluded(&start) => start.checked_add(1).expect("subrange start overflow"),
        Bound::Unbounded => 0,
    };
    let end = match subrange.end_bound() {
        Bound::Included(&end) => end.checked_add(1).expect("subrange end overflow"),
        Bound::Excluded(&end) => end,
        Bound::Unbounded => buffer_range.iter().len(),
    };
    assert!(start <= end && end <= buffer_range.iter().len(), "invalid subrange");
    (buffer_range.start + start..buffer_range.start + end).into()
}
