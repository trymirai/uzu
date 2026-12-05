use std::{ops::Range, sync::Arc, time::Instant};

use ash::vk;

use crate::backends::{
    common::{TimestampSource, TimestampSpan},
    vulkan::{Error, VkDevice},
};

// Timestamps per query pool; a command buffer with more spans appends pools.
const QUERIES_PER_POOL: u32 = 4096;

// Times debug groups by their nested path, matching the Metal backend's recorder.
pub struct VkTimestampRecorder {
    device: Arc<VkDevice>,
    pools: Vec<vk::QueryPool>,
    spans: Vec<(String, Range<u32>)>,
    open_spans: Vec<usize>,
    query_count: u32,
    // First query pool creation error; reported when the command buffer completes.
    error: Option<vk::Result>,
}

impl VkTimestampRecorder {
    pub fn new(device: Arc<VkDevice>) -> Self {
        Self {
            device,
            pools: Vec::new(),
            spans: Vec::new(),
            open_spans: Vec::new(),
            query_count: 0,
            error: None,
        }
    }

    pub fn start(
        &mut self,
        label: &str,
        command_buffer: vk::CommandBuffer,
    ) {
        if self.error.is_some() {
            return;
        }
        let name = match self.open_spans.last() {
            Some(&parent) => format!("{}/{label}", self.spans[parent].0),
            None => label.to_owned(),
        };
        let Some(query) = self.write(command_buffer) else {
            return;
        };
        self.open_spans.push(self.spans.len());
        self.spans.push((name, query..query));
    }

    pub fn end(
        &mut self,
        command_buffer: vk::CommandBuffer,
    ) {
        // A start skipped for the same reason left no span to end.
        if self.error.is_some() {
            return;
        }
        let span = self.open_spans.pop().expect("timestamp ended without a start");
        if let Some(query) = self.write(command_buffer) {
            self.spans[span].1.end = query;
        }
    }

    fn write(
        &mut self,
        command_buffer: vk::CommandBuffer,
    ) -> Option<u32> {
        let query = self.query_count;
        if query / QUERIES_PER_POOL == self.pools.len() as u32 {
            let info =
                vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(QUERIES_PER_POOL);
            match unsafe { self.device.create_query_pool(&info, None) } {
                Ok(pool) => {
                    unsafe { self.device.reset_query_pool(pool, 0, QUERIES_PER_POOL) };
                    self.pools.push(pool);
                },
                Err(error) => {
                    self.error = Some(error);
                    return None;
                },
            }
        }
        let pool = self.pools[(query / QUERIES_PER_POOL) as usize];
        unsafe {
            self.device.cmd_write_timestamp2(
                command_buffer,
                vk::PipelineStageFlags2::BOTTOM_OF_PIPE,
                pool,
                query % QUERIES_PER_POOL,
            );
        }
        self.query_count += 1;
        Some(query)
    }

    // Anchors ticks to the host clock using the final slice's end tick, bounded by [submitted, completed].
    pub fn resolve(
        &self,
        end_tick: u64,
        submitted: Instant,
        completed: Instant,
    ) -> Result<Box<[TimestampSpan]>, Error> {
        if let Some(error) = self.error {
            return Err(error.into());
        }
        let mut ticks = vec![0u64; self.query_count as usize];
        for (&pool, chunk) in self.pools.iter().zip(ticks.chunks_mut(QUERIES_PER_POOL as usize)) {
            unsafe {
                self.device.get_query_pool_results(
                    pool,
                    0,
                    chunk,
                    vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
                )
            }?;
        }
        let limits = &self.device.physical_device.limits;
        // Clamp minor driver jitter so recorded ticks stay monotonically non-decreasing.
        for i in 1..ticks.len() {
            if limits.timestamp_ticks_between(ticks[i - 1], ticks[i]) == 0 {
                ticks[i] = ticks[i - 1];
            }
        }
        let instant = |query: u32| {
            let before_end = limits.timestamp_duration(ticks[query as usize], end_tick);
            completed.checked_sub(before_end).map_or(submitted, |t| t.max(submitted))
        };
        Ok(self
            .spans
            .iter()
            .map(|(name, queries)| TimestampSpan {
                name: name.clone(),
                source: TimestampSource::Gpu,
                start: instant(queries.start),
                end: instant(queries.end),
            })
            .collect())
    }
}

impl Drop for VkTimestampRecorder {
    fn drop(&mut self) {
        for &pool in &self.pools {
            unsafe { self.device.destroy_query_pool(pool, None) };
        }
    }
}
