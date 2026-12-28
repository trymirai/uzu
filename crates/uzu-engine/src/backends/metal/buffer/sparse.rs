use std::{collections::BTreeMap, range::Range, sync::Arc};

use metal::{
    MTL4CommandQueue, MTL4CommandQueueExt, MTL4UpdateSparseBufferMappingOperation, MTLBuffer, MTLDeviceExt,
    MTLResidencySetExt, MTLResourceOptions, MTLSharedEventExt, MTLSharedEventListener, MTLSharedEventNotificationBlock,
    MTLSparseTextureMappingMode,
};
use objc2::{rc::Retained, runtime::ProtocolObject};
use parking_lot::Mutex;

use crate::backends::{
    common::{Buffer, GpuBuffer, SparseBuffer},
    metal::{
        Metal, context::MetalContext, error::MetalError, heaps::MetalHeapPage, metal_extensions::SparsePageSizeExt,
    },
};

pub struct MetalSparseBuffer {
    buffer: Retained<ProtocolObject<dyn MTLBuffer>>,
    /// Mapped extents by their first virtual page. They never overlap.
    extents: BTreeMap<usize, MetalHeapPage>,
    /// High-water mark of `map`. Unmapping a range does not lower it.
    length: usize,
    capacity: usize,
    context: Arc<MetalContext>,
}

impl MetalSparseBuffer {
    pub(in crate::backends::metal) fn new(
        context: Arc<MetalContext>,
        capacity: usize,
    ) -> Result<Self, MetalError> {
        let page_size = context.heaps.page_size();

        let buffer = context
            .device
            .new_buffer_with_placement_sparse_page_size(
                capacity.next_multiple_of(page_size.in_bytes()),
                MTLResourceOptions::STORAGE_MODE_PRIVATE,
                page_size,
            )
            .ok_or(MetalError::CannotCreateBuffer)?;

        context.residency_set.add_allocation(buffer.as_ref());
        context.residency_set.commit();
        context.residency_set.request_residency();

        Ok(Self {
            buffer,
            extents: BTreeMap::new(),
            length: 0,
            capacity,
            context,
        })
    }

    pub(super) fn mtl_buffer(&self) -> &Retained<ProtocolObject<dyn MTLBuffer>> {
        &self.buffer
    }
}

impl Buffer<Metal> for MetalSparseBuffer {
    fn size(&self) -> usize {
        self.capacity
    }
}

impl GpuBuffer<Metal> for MetalSparseBuffer {}

impl MetalSparseBuffer {
    /// Maps unmapped pages `pages`.
    fn map_pages(
        &mut self,
        pages: Range<usize>,
    ) -> Result<(), MetalError> {
        let mut sparse_state = self.context.sparse_state.lock();
        let batches = self.context.heaps.allocate(pages.iter().len())?;
        let mut first_page = pages.start;
        for batch in batches {
            let page_count = batch.range().iter().len();
            self.context.sparse_queue.update_buffer_mappings(
                &self.buffer,
                Some(batch.heap()),
                &[MTL4UpdateSparseBufferMappingOperation::new(
                    MTLSparseTextureMappingMode::Map,
                    first_page..first_page + page_count,
                    batch.range().start,
                )],
            );
            self.extents.insert(first_page, batch);
            first_page += page_count;
        }
        sparse_state.did_ops = true;
        Ok(())
    }

    /// Splits the extent around `page`, so that no extent crosses it.
    fn split_extent_at(
        &mut self,
        page: usize,
    ) {
        if let Some((&start, extent)) = self.extents.range_mut(..page).next_back()
            && start + extent.range().iter().len() > page
        {
            let rest = extent.split_off(page - start);
            self.extents.insert(page, rest);
        }
    }

    /// Unmaps `extents` after the compute work submitted so far, and then returns their pages to the heaps.
    ///
    /// The wait matters when a dropped stream left work behind that nobody tracks.
    fn release(
        &self,
        extents: BTreeMap<usize, MetalHeapPage>,
    ) {
        if extents.is_empty() {
            return;
        }
        let operations: Vec<_> = extents
            .iter()
            .map(|(&start, extent)| {
                MTL4UpdateSparseBufferMappingOperation::new(
                    MTLSparseTextureMappingMode::Unmap,
                    start..start + extent.range().iter().len(),
                    0,
                )
            })
            .collect();
        let context = &self.context;
        let mut sparse_state = context.sparse_state.lock();
        sparse_state.release_value += 1;
        let value = sparse_state.release_value;
        context.command_queue.signal_event(&context.compute_event, value);
        context.sparse_queue.wait_for_event(&context.compute_event, value);
        context.sparse_queue.update_buffer_mappings(&self.buffer, None, &operations);
        sparse_state.did_ops = true;
        let retain = Mutex::new(Some((self.buffer.clone(), extents)));
        context.release_event.notify_listener(
            &MTLSharedEventListener::shared(),
            value,
            &MTLSharedEventNotificationBlock::new(move |_, _| drop(retain.lock().take())),
        );
        context.sparse_queue.signal_event(context.release_event.as_ref(), value);
    }

    fn page_range(
        &self,
        range: Range<usize>,
    ) -> Range<usize> {
        let page_size = self.page_size();
        assert!(
            range.start.is_multiple_of(page_size) && range.end.is_multiple_of(page_size),
            "sparse range is not page aligned"
        );
        assert!(range.end <= self.capacity.next_multiple_of(page_size), "sparse range exceeds the buffer");
        (range.start / page_size..range.end / page_size).into()
    }
}

impl SparseBuffer<Metal> for MetalSparseBuffer {
    fn map(
        &mut self,
        until: usize,
    ) -> Result<(), MetalError> {
        if until <= self.length {
            return Ok(());
        }

        let old_page_count = self.length.div_ceil(self.page_size());
        let new_page_count = until.div_ceil(self.page_size());
        if new_page_count > old_page_count {
            self.map_pages((old_page_count..new_page_count).into())?;
        }
        self.length = until;

        Ok(())
    }

    fn page_size(&self) -> usize {
        self.context.heaps.page_size().in_bytes()
    }

    fn map_range(
        &mut self,
        range: Range<usize>,
    ) -> Result<(), MetalError> {
        let pages = self.page_range(range);
        let mut page = pages.start;
        while page < pages.end {
            let covering = self.extents.range(..=page).next_back();
            if let Some(end) = covering.map(|(&start, extent)| start + extent.range().iter().len())
                && end > page
            {
                page = end;
                continue;
            }
            let end = self.extents.range(page..).next().map_or(pages.end, |(&start, _)| start.min(pages.end));
            self.map_pages((page..end).into())?;
            page = end;
        }
        self.length = self.length.max(range.end.min(self.capacity));
        Ok(())
    }

    fn unmap_range(
        &mut self,
        range: Range<usize>,
    ) {
        let pages = self.page_range(range);
        if pages.is_empty() {
            return;
        }
        self.split_extent_at(pages.start);
        self.split_extent_at(pages.end);
        let mut released = self.extents.split_off(&pages.start);
        self.extents.append(&mut released.split_off(&pages.end));
        self.release(released);
    }

    fn mapped_bytes(&self) -> usize {
        self.extents.values().map(|extent| extent.range().iter().len()).sum::<usize>() * self.page_size()
    }
}

impl Drop for MetalSparseBuffer {
    fn drop(&mut self) {
        let extents = std::mem::take(&mut self.extents);
        self.release(extents);

        self.context.residency_set.remove_allocation(self.buffer.as_ref());
        self.context.residency_set.commit();
    }
}

#[cfg(test)]
#[path = "../../../../unit/backends/metal/buffer/sparse_test.rs"]
mod tests;
