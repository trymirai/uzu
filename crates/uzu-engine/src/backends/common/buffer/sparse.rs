use std::range::Range;

use crate::backends::common::{Backend, Buffer, GpuBuffer};

pub trait SparseBuffer<B: Backend>: GpuBuffer<B> {
    /// Maps everything from the furthest byte mapped so far up to `until`. Holes made by [`Self::unmap_range`]
    /// stay holes.
    fn map(
        &mut self,
        until: usize,
    ) -> Result<(), B::Error>;

    /// Granularity of [`Self::map_range`] and [`Self::unmap_range`] in bytes.
    fn page_size(&self) -> usize;

    /// Maps the pages of a page-aligned byte range that are not mapped yet.
    fn map_range(
        &mut self,
        range: Range<usize>,
    ) -> Result<(), B::Error>;

    /// Releases the pages of a page-aligned byte range. No submitted or encoded GPU work may still use them.
    fn unmap_range(
        &mut self,
        range: Range<usize>,
    );

    fn mapped_bytes(&self) -> usize;
}

impl<B: Backend<SparseBuffer = !>> Buffer<B> for ! {
    fn size(&self) -> usize {
        *self
    }
}

impl<B: Backend<SparseBuffer = !>> GpuBuffer<B> for ! {}

impl<B: Backend<SparseBuffer = !>> SparseBuffer<B> for ! {
    fn map(
        &mut self,
        _until: usize,
    ) -> Result<(), B::Error> {
        *self
    }

    fn page_size(&self) -> usize {
        *self
    }

    fn map_range(
        &mut self,
        _range: Range<usize>,
    ) -> Result<(), B::Error> {
        *self
    }

    fn unmap_range(
        &mut self,
        _range: Range<usize>,
    ) {
        *self
    }

    fn mapped_bytes(&self) -> usize {
        *self
    }
}
