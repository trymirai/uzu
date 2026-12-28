use std::{any::Any, range::Range, sync::Arc};

use futures::executor::block_on;

use crate::{
    backends::common::{
        Backend, CommandBufferEncoding, CommandBufferExecutable, CommandBufferPending, Context, DeviceCapabilities,
        GpuBuffer, Kernels, SparseBuffer,
        kernel::{
            AttentionKernel,
            attention::{DemotedCodes, KVPlacement},
        },
    },
    encodable_block::mixer::attention::{
        ATTENTION_SUFFIX_CAPACITY,
        state::{AttentionState, KVCache},
    },
    utils::ranges,
};

/// INT4 codes of the rows whose INT8 pages are gone. Scales stay where they were.
pub struct DemotedKV<B: Backend> {
    k_codes: B::SparseBuffer,
    v_codes: B::SparseBuffer,
    placement: Arc<KVPlacement<B>>,
}

impl<B: Backend> DemotedKV<B> {
    pub fn codes(&self) -> DemotedCodes<'_, B> {
        DemotedCodes {
            k_codes: &self.k_codes,
            v_codes: &self.v_codes,
            placement: &self.placement,
        }
    }
}

/// Converts rows of one cache from INT8 to INT4.
pub(super) struct Demoter<B: Backend> {
    kernel: Arc<<B::Kernels as Kernels<B>>::AttentionKernel>,
    max_elements: u32,
    tile_keys: u32,
}

impl<B: Backend> Demoter<B> {
    pub fn new(
        kernel: &Arc<<B::Kernels as Kernels<B>>::AttentionKernel>,
        max_elements: u32,
        context: &B::Context,
    ) -> Option<Self> {
        let tile_keys = kernel.demotion_tile_keys()?;
        context.device_capabilities().contains(DeviceCapabilities::SPARSE_BUFFERS).then(|| Self {
            kernel: kernel.clone(),
            max_elements,
            tile_keys,
        })
    }
}

fn sparse<B: Backend>(buffer: &dyn GpuBuffer<B>) -> &B::SparseBuffer {
    (buffer as &dyn Any).downcast_ref().expect("a cache that supports demotion is sparse")
}

fn sparse_mut<B: Backend>(buffer: &mut dyn GpuBuffer<B>) -> &mut B::SparseBuffer {
    (buffer as &mut dyn Any).downcast_mut().expect("a cache that supports demotion is sparse")
}

fn scaled(
    range: Range<u32>,
    bytes: usize,
) -> Range<usize> {
    (range.start as usize * bytes..range.end as usize * bytes).into()
}

impl<B: Backend> KVCache<B> {
    /// Bytes of physical memory that back the codes and scales.
    pub fn mapped_bytes(&self) -> usize {
        let demoted = self.demoted.iter().flat_map(|demoted| [&demoted.k_codes, &demoted.v_codes]);
        [&self.k_codes, &self.v_codes, &self.k_scales, &self.v_scales]
            .into_iter()
            .map(|buffer| match (buffer.as_ref() as &dyn Any).downcast_ref::<B::SparseBuffer>() {
                Some(sparse) => sparse.mapped_bytes(),
                None => buffer.size(),
            })
            .chain(demoted.map(SparseBuffer::mapped_bytes))
            .sum()
    }

    pub fn demoted_tiles(&self) -> &[Range<u32>] {
        self.demoted.as_ref().map_or(&[], |demoted| demoted.placement.demoted_tiles())
    }
}

impl<B: Backend> AttentionState<B> {
    /// Keeps the whole cache INT8, for a layer that shares it and can't read INT4 rows.
    pub fn forbid_demotion(&mut self) {
        self.demoter = None;
    }

    /// Keys in a tile, or `None` when this cache can't hold INT4 rows.
    pub fn demotion_tile_keys(&self) -> Option<u32> {
        self.demoter.as_ref().map(|demoter| demoter.tile_keys)
    }

    fn tile_code_bytes(&self) -> usize {
        self.demotion_tile_keys().map_or(0, |tile_keys| self.kv.layout.code_bytes(tile_keys))
    }

    /// The smallest aligned run of tiles whose INT8 and INT4 codes both fill whole pages, or `None` when this cache
    /// can't hold INT4 rows.
    pub fn demotion_unit_tiles(&self) -> Option<u32> {
        self.demoter.as_ref()?;
        let page_size = sparse::<B>(self.kv.k_codes.as_ref()).page_size();
        let int4_tile_bytes = self.tile_code_bytes() / 2;
        Some((page_size / ranges::gcd(page_size, int4_tile_bytes)) as u32)
    }

    /// Bytes that demoting one tile gives back: half of its keys and half of its values.
    pub fn demotion_tile_saving(&self) -> usize {
        self.tile_code_bytes()
    }

    /// Bytes behind the codes and scales once a prefill has taken the context to `context_length` with `incoming` new
    /// tokens, with the tiles demoted so far.
    pub fn forecast_bytes(
        &self,
        context_length: u32,
        incoming: u32,
    ) -> usize {
        // The last chunk goes behind the committed rows, also in a full ring.
        let suffix = incoming.min(ATTENTION_SUFFIX_CAPACITY);
        let keys = self.cache().required_prefix_len(context_length - suffix) + suffix;
        let bytes =
            |buffer: &dyn GpuBuffer<B>, needed: usize| match (buffer as &dyn Any).downcast_ref::<B::SparseBuffer>() {
                Some(sparse) => needed.next_multiple_of(sparse.page_size()),
                None => buffer.size(),
            };
        let kv = &self.kv;
        let needed = 2 * bytes(kv.k_codes.as_ref(), kv.layout.code_bytes(keys))
            + 2 * bytes(kv.k_scales.as_ref(), kv.layout.scale_bytes(keys))
            - ranges::count(kv.demoted_tiles()) as usize * self.demotion_tile_saving();
        needed.max(kv.mapped_bytes())
    }

    /// Converts `tiles` that are still INT8 and releases their INT8 pages. No work that reads this cache may be in
    /// flight. On an error the cache stays as it was. `shared` lets caches with equal placements share their lists.
    pub fn demote(
        &mut self,
        tiles: &[Range<u32>],
        shared: &mut Option<Arc<KVPlacement<B>>>,
        context: &B::Context,
    ) -> Result<(), B::Error> {
        let unit = self.demotion_unit_tiles().expect("demotion is not supported");
        let tile_keys = self.demotion_tile_keys().unwrap();
        assert!(
            tiles.iter().all(|range| range.start.is_multiple_of(unit) && range.end.is_multiple_of(unit)),
            "demoted tiles don't fill whole pages"
        );
        assert!(
            tiles.last().is_none_or(|range| range.end * tile_keys <= self.cache().prefix_len()),
            "demotion of rows that are not committed"
        );
        let added = ranges::subtract(tiles, self.kv.demoted_tiles());
        if added.is_empty() {
            return Ok(());
        }
        let demoted_tiles = ranges::union(self.kv.demoted_tiles(), &added);
        let placement = match shared {
            Some(placement) if placement.demoted_tiles() == demoted_tiles => placement.clone(),
            _ => {
                shared.insert(Arc::new(KVPlacement::new(demoted_tiles.into_boxed_slice(), tile_keys, context)?)).clone()
            },
        };

        let demoter = self.demoter.as_ref().unwrap();
        if self.kv.demoted.is_none() {
            let bytes = self.kv.layout.demoted_code_bytes(demoter.max_elements);
            self.kv.demoted = Some(DemotedKV {
                k_codes: context.create_sparse_buffer(bytes)?,
                v_codes: context.create_sparse_buffer(bytes)?,
                // Replaced below. Until then nothing reads it.
                placement: placement.clone(),
            });
            if let Err(error) = self.convert(&added, context) {
                self.kv.demoted = None;
                return Err(error);
            }
        } else {
            self.convert(&added, context)?;
        }
        self.kv.demoted.as_mut().unwrap().placement = placement;

        let tile_bytes = self.tile_code_bytes();
        for range in added {
            for buffer in [&mut self.kv.k_codes, &mut self.kv.v_codes] {
                sparse_mut::<B>(buffer.as_mut()).unmap_range(scaled(range, tile_bytes));
            }
        }
        Ok(())
    }

    /// Fills INT4 codes of `tiles` and waits for them. Maps nothing on an error.
    fn convert(
        &mut self,
        tiles: &[Range<u32>],
        context: &B::Context,
    ) -> Result<(), B::Error> {
        let int4_tile_bytes = self.tile_code_bytes() / 2;
        let kernel = &self.demoter.as_ref().unwrap().kernel;
        let kv = &mut self.kv;
        let demoted = kv.demoted.as_mut().unwrap();
        let mut run = || -> Result<(), B::Error> {
            for &range in tiles {
                demoted.k_codes.map_range(scaled(range, int4_tile_bytes))?;
                demoted.v_codes.map_range(scaled(range, int4_tile_bytes))?;
            }
            let mut command_buffer = context.create_command_buffer(Some("kv demotion"), None)?;
            for &range in tiles {
                kernel.encode_demote(
                    [kv.k_codes.as_ref(), kv.v_codes.as_ref()],
                    [&mut demoted.k_codes, &mut demoted.v_codes],
                    range,
                    &mut command_buffer,
                )?;
            }
            block_on(command_buffer.end_encoding().submit().wait_until_completed())?;
            Ok(())
        };
        let result = run();
        if result.is_err() {
            for &range in tiles {
                demoted.k_codes.unmap_range(scaled(range, int4_tile_bytes));
                demoted.v_codes.unmap_range(scaled(range, int4_tile_bytes));
            }
        }
        result
    }
}
