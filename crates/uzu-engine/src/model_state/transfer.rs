use serde::{Serialize, de::DeserializeOwned};

use super::{Block, Rows, StateError, invalid};
use crate::backends::common::{
    Backend, BufferMut, BufferRef, CommandBuffer, CommandBufferEncoding, CommandBufferExecutable, CommandBufferPending,
    Context, CpuBuffer, GlobalBufferCpuGpu, GpuBuffer, Kernels,
    kernel::{
        AttentionKernel,
        kv_layout::{KVLayout, KVPlane},
    },
};

enum BufferLayout {
    Snapshot(usize),
    Kv {
        rows: Rows,
        layout: KVLayout,
        plane: KVPlane,
        row_offset: u32,
    },
}

/// Transfers the persistent buffers of one quiescent model state in layer order.
pub struct StateTransfer<'a, B: Backend> {
    pub(crate) base: u32,
    pub(crate) end: u32,
    input: Option<std::slice::Iter<'a, Block>>,
    blocks: Vec<Block>,
    staging: Vec<(usize, usize, B::GlobalGpuBuffer)>,
    command: <B::CommandBuffer as CommandBuffer>::Encoding,
}

impl<'a, B: Backend> StateTransfer<'a, B> {
    pub(crate) fn new(
        base: u32,
        end: u32,
        input: Option<&'a [Block]>,
        context: &B::Context,
    ) -> Result<Self, StateError<B>> {
        Ok(Self {
            base,
            end,
            input: input.map(|blocks| blocks.iter()),
            blocks: Vec::new(),
            staging: Vec::new(),
            command: context.create_command_buffer(Some("transfer model state"), None).map_err(StateError::Backend)?,
        })
    }

    pub(crate) fn restoring(&self) -> bool {
        self.input.is_some()
    }

    fn input_block(
        &mut self,
        rows: Option<Rows>,
    ) -> Result<Option<&'a [u8]>, StateError<B>> {
        let Some(blocks) = &mut self.input else {
            return Ok(None);
        };
        let block = blocks.next().ok_or_else(|| invalid("missing state block"))?;
        if block.rows != rows {
            return Err(invalid("unexpected state block layout").into());
        }
        Ok(Some(&block.data))
    }

    pub(crate) fn metadata<T: Serialize + DeserializeOwned>(
        &mut self,
        value: &mut T,
    ) -> Result<(), StateError<B>> {
        if let Some(data) = self.input_block(None)? {
            *value = serde_json::from_slice(data).map_err(std::io::Error::from)?;
        } else {
            self.blocks.push(Block {
                rows: None,
                data: serde_json::to_vec(value).map_err(std::io::Error::from)?,
            });
        }
        Ok(())
    }

    pub(crate) fn recurrent<const N: usize>(
        &mut self,
        empty: &mut bool,
        buffers: [&mut B::GlobalGpuBuffer; N],
    ) -> Result<(), StateError<B>> {
        self.metadata(empty)?;
        for buffer in buffers {
            let size = if *empty {
                0
            } else {
                crate::backends::common::Buffer::size(buffer)
            };
            self.snapshot(buffer, size)?;
        }
        Ok(())
    }

    pub(crate) fn snapshot(
        &mut self,
        buffer: &mut B::GlobalGpuBuffer,
        size: usize,
    ) -> Result<(), StateError<B>> {
        self.buffer(buffer, BufferLayout::Snapshot(size))
    }

    pub(crate) fn kv(
        &mut self,
        buffer: &mut dyn GpuBuffer<Backend = B>,
        layout: KVLayout,
        plane: KVPlane,
        window: Option<u32>,
        divisor: u32,
        row_offset: u32,
    ) -> Result<(), StateError<B>> {
        let rows = Rows {
            stride: plane.row_bytes(layout),
            window,
            divisor,
        };
        self.buffer(
            buffer,
            BufferLayout::Kv {
                rows,
                layout,
                plane,
                row_offset,
            },
        )
    }

    fn buffer(
        &mut self,
        buffer: &mut dyn GpuBuffer<Backend = B>,
        layout: BufferLayout,
    ) -> Result<(), StateError<B>> {
        let (rows, size) = match layout {
            BufferLayout::Snapshot(size) => (None, size),
            BufferLayout::Kv {
                rows,
                ..
            } => (Some(rows), rows.size(self.base, self.end)?),
        };
        let input = self.input_block(rows)?;
        if input.is_some_and(|data| data.len() != size) {
            return Err(invalid("incorrect state buffer size").into());
        }
        let block_index = self.blocks.len();
        if input.is_none() {
            self.blocks.push(Block {
                rows,
                data: Vec::new(),
            });
        }
        if size == 0 {
            return Ok(());
        }

        let context = self.command.context();
        let mut stage = if let Some(data) = input {
            let mut upload = context.create_buffer_cpu_gpu(size).map_err(StateError::Backend)?;
            upload.as_slice_mut::<u8>()[..size].copy_from_slice(data);
            upload.handoff().map_err(StateError::Backend)?
        } else {
            context.create_buffer_gpu(size).map_err(StateError::Backend)?
        };
        if let BufferLayout::Kv {
            rows,
            layout,
            plane,
            row_offset,
        } = layout
        {
            let mut logical = rows.range(self.base, self.end);
            let mut offset = 0;
            while !logical.is_empty() {
                let first = rows.window.map_or(logical.start, |window| logical.start % window);
                let count = rows
                    .window
                    .map_or(logical.end - logical.start, |window| (logical.end - logical.start).min(window - first));
                let end = offset + count as usize * rows.stride;
                let first = first.checked_add(row_offset).ok_or_else(|| invalid("KV row offset overflow"))?;
                if input.is_some() {
                    <B::Kernels as Kernels>::AttentionKernel::copy_kv_rows(
                        (&stage).subrange(offset..end),
                        &mut *buffer,
                        layout,
                        plane,
                        first,
                        count,
                        true,
                        &mut self.command,
                    )
                } else {
                    <B::Kernels as Kernels>::AttentionKernel::copy_kv_rows(
                        &*buffer,
                        (&mut stage).subrange_mut(offset..end),
                        layout,
                        plane,
                        first,
                        count,
                        false,
                        &mut self.command,
                    )
                }
                .map_err(StateError::Backend)?;
                logical.start += count;
                offset = end;
            }
        } else if input.is_some() {
            self.command.encode_copy((&stage).subrange(..size), buffer.subrange_mut(..size));
        } else {
            self.command.encode_copy((&*buffer).subrange(..size), (&mut stage).subrange_mut(..size));
        }
        self.staging.push((block_index, size, stage));
        Ok(())
    }

    pub(crate) async fn finish(
        mut self,
        context: &B::Context,
    ) -> Result<Vec<Block>, StateError<B>> {
        if self.input.as_ref().is_some_and(|blocks| blocks.len() != 0) {
            return Err(invalid("extra state blocks").into());
        }
        let pending = self.command.end_encoding().submit().wait_until_completed();
        // NOTE: Native commands borrow the live buffers. Finish before yielding their borrow to the caller.
        #[cfg(not(target_arch = "wasm32"))]
        futures_lite::future::block_on(pending).map_err(StateError::Backend)?;
        #[cfg(target_arch = "wasm32")]
        pending.await.map_err(StateError::Backend)?;
        if self.input.is_none() {
            for (index, size, stage) in self.staging {
                self.blocks[index].data =
                    context.copyout::<u8>((&stage).subrange(..size)).await.map_err(StateError::Backend)?;
            }
        }
        Ok(self.blocks)
    }
}
