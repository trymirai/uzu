use std::{ops::Range, sync::Arc, time::Duration};

use ash::vk;

use crate::backends::{
    common::{TimestampSource, TimestampSpan},
    vulkan::{Error, VkCommandBufferError, VkDevice, VkSegmentTiming},
};

// Timestamps in one query pool; a command buffer with more spans adds pools.
const QUERIES_PER_POOL: u32 = 4096;

// A query pool the GPU writes timestamps into. Each submission that writes it keeps it alive until it completes.
pub struct VkTimestampQueries {
    device: Arc<VkDevice>,
    pool: vk::QueryPool,
}

impl Drop for VkTimestampQueries {
    fn drop(&mut self) {
        unsafe { self.device.destroy_query_pool(self.pool, None) };
    }
}

// Times debug groups, named by their path of nested groups, like the Metal backend's recorder.
pub struct VkTimestampRecorder {
    device: Arc<VkDevice>,
    pools: Vec<Arc<VkTimestampQueries>>,
    spans: Vec<(String, Range<u32>)>,
    open_spans: Vec<usize>,
    query_count: u32,
    // The first query pool that could not be created; waiting for the command buffer reports it.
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

    // Returns the query pool the timestamp goes to, for the submission to keep.
    pub fn start(
        &mut self,
        label: &str,
        command_buffer: vk::CommandBuffer,
    ) -> Option<Arc<VkTimestampQueries>> {
        if !self.recording() {
            return None;
        }
        let name = match self.open_spans.last() {
            Some(&parent) => format!("{}/{label}", self.spans[parent].0),
            None => label.to_owned(),
        };
        let (query, pool) = self.write(command_buffer)?;
        self.open_spans.push(self.spans.len());
        self.spans.push((name, query..query));
        Some(pool)
    }

    pub fn end(
        &mut self,
        command_buffer: vk::CommandBuffer,
    ) -> Option<Arc<VkTimestampQueries>> {
        // A start skipped for the same reason left no span to end.
        if !self.recording() {
            return None;
        }
        let span = self.open_spans.pop().expect("timestamp ended without a start");
        let (query, pool) = self.write(command_buffer)?;
        self.spans[span].1.end = query;
        Some(pool)
    }

    fn recording(&self) -> bool {
        self.error.is_none() && self.device.physical_device.limits.timestamp_valid_bits != 0
    }

    fn write(
        &mut self,
        command_buffer: vk::CommandBuffer,
    ) -> Option<(u32, Arc<VkTimestampQueries>)> {
        let query = self.query_count;
        if query / QUERIES_PER_POOL == self.pools.len() as u32 {
            let info =
                vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(QUERIES_PER_POOL);
            match unsafe { self.device.create_query_pool(&info, None) } {
                Ok(pool) => {
                    unsafe { self.device.reset_query_pool(pool, 0, QUERIES_PER_POOL) };
                    self.pools.push(Arc::new(VkTimestampQueries {
                        device: self.device.clone(),
                        pool,
                    }));
                },
                Err(error) => {
                    self.error = Some(error);
                    return None;
                },
            }
        }
        let pool = self.pools[(query / QUERIES_PER_POOL) as usize].clone();
        unsafe {
            self.device.cmd_write_timestamp2(
                command_buffer,
                vk::PipelineStageFlags2::BOTTOM_OF_PIPE,
                pool.pool,
                query % QUERIES_PER_POOL,
            );
        }
        self.query_count += 1;
        Some((query, pool))
    }

    // Places the ticks on the host clock: the last segment's final timestamp is the moment the host saw it complete,
    // which trails the GPU by the time the completion thread takes to wake.
    pub fn resolve(
        &self,
        last_segment: Option<&VkSegmentTiming>,
    ) -> Result<Box<[TimestampSpan]>, Error> {
        if let Some(error) = self.error {
            return Err(VkCommandBufferError::Vulkan(error).into());
        }
        let Some(anchor) = last_segment else {
            return Err(Error::NotSupported);
        };
        let mut ticks = vec![0u64; self.query_count as usize];
        for (pool, chunk) in self.pools.iter().zip(ticks.chunks_mut(QUERIES_PER_POOL as usize)) {
            unsafe {
                self.device.get_query_pool_results(
                    pool.pool,
                    0,
                    chunk,
                    vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
                )
            }
            .map_err(VkCommandBufferError::Vulkan)?;
        }
        let limits = &self.device.physical_device.limits;
        let mask = u64::MAX >> (64 - limits.timestamp_valid_bits);
        let instant = |query: u32| {
            let before_end = anchor.end_tick.wrapping_sub(ticks[query as usize]) & mask;
            anchor
                .completed
                .checked_sub(Duration::from_secs_f64(before_end as f64 * f64::from(limits.timestamp_period) * 1e-9))
                .ok_or(VkCommandBufferError::TimestampRange)
        };
        self.spans
            .iter()
            .map(|(name, queries)| {
                Ok(TimestampSpan {
                    name: name.clone(),
                    source: TimestampSource::Gpu,
                    start: instant(queries.start)?,
                    end: instant(queries.end)?,
                })
            })
            .collect()
    }
}
