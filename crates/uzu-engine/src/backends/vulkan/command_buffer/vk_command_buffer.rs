use std::{mem::take, sync::Arc, time::Duration};

use futures::channel::oneshot;

use crate::backends::{
    common::{CommandBuffer, CommandBufferCompleted, CommandBufferExecutable, CommandBufferPending, TimestampSpan},
    vulkan::{
        Error, VkCommandBufferEncoding, VkCommandBufferError, VkCommandPool, VkContext, VkSegmentTiming,
        VkTimestampRecorder, Vulkan,
    },
};

pub struct VkCommandBuffer;

impl CommandBuffer for VkCommandBuffer {
    type Backend = Vulkan;

    type Encoding = VkCommandBufferEncoding;
    type Executable = VkCommandBufferExecutable;
    type Pending = VkCommandBufferPending;
    type Completed = VkCommandBufferCompleted;
}

pub struct VkCommandBufferExecutable {
    context: Arc<VkContext>,
    command_pool: Option<VkCommandPool>,
    retained: Vec<Arc<dyn Send + Sync>>,
    segments: Vec<oneshot::Receiver<Result<Option<VkSegmentTiming>, Error>>>,
    timestamps: Option<VkTimestampRecorder>,
}

impl VkCommandBufferExecutable {
    pub fn new(
        context: Arc<VkContext>,
        command_pool: VkCommandPool,
        retained: Vec<Arc<dyn Send + Sync>>,
        segments: Vec<oneshot::Receiver<Result<Option<VkSegmentTiming>, Error>>>,
        timestamps: Option<VkTimestampRecorder>,
    ) -> Self {
        Self {
            context,
            command_pool: Some(command_pool),
            retained,
            segments,
            timestamps,
        }
    }

    pub fn try_submit(mut self) -> Result<VkCommandBufferPending, Error> {
        let command_pool = self.command_pool.take().expect("executable owns its command pool until submission");
        let last = self.context.command_queue().submit(self.context.clone(), command_pool, take(&mut self.retained))?;
        let mut segments = take(&mut self.segments);
        segments.push(last);
        Ok(VkCommandBufferPending {
            segments,
            timestamps: self.timestamps.take(),
        })
    }
}

impl CommandBufferExecutable for VkCommandBufferExecutable {
    type CommandBuffer = VkCommandBuffer;

    fn submit(self) -> VkCommandBufferPending {
        self.try_submit().unwrap_or_else(|error| VkCommandBufferPending {
            segments: vec![failed_segment(error)],
            timestamps: None,
        })
    }
}

impl Drop for VkCommandBufferExecutable {
    fn drop(&mut self) {
        if let Some(command_pool) = self.command_pool.take() {
            self.context.command_queue().recycle(command_pool);
        }
    }
}

pub struct VkCommandBufferCompleted {
    gpu_execution_time: Option<Duration>,
    timestamps: Box<[TimestampSpan]>,
}

impl CommandBufferCompleted for VkCommandBufferCompleted {
    type CommandBuffer = VkCommandBuffer;

    fn gpu_execution_time(&self) -> Option<Duration> {
        self.gpu_execution_time
    }

    fn timestamps(&self) -> &[TimestampSpan] {
        &self.timestamps
    }
}

pub struct VkCommandBufferPending {
    segments: Vec<oneshot::Receiver<Result<Option<VkSegmentTiming>, Error>>>,
    timestamps: Option<VkTimestampRecorder>,
}

impl CommandBufferPending for VkCommandBufferPending {
    type CommandBuffer = VkCommandBuffer;

    async fn wait_until_completed(self) -> Result<VkCommandBufferCompleted, Error> {
        let Self {
            segments,
            timestamps,
        } = self;
        let mut timings = Vec::with_capacity(segments.len());
        for segment in segments {
            timings.push(segment.await.map_err(|_| VkCommandBufferError::Wait)??);
        }
        // Segments run one after another, so their GPU times add up.
        let gpu_execution_time = timings.iter().map(|timing| timing.as_ref().map(|timing| timing.duration)).sum();
        let timestamps = match timestamps {
            Some(recorder) => recorder.resolve(timings.last().and_then(Option::as_ref))?,
            None => Box::default(),
        };
        Ok(VkCommandBufferCompleted {
            gpu_execution_time,
            timestamps,
        })
    }
}

// A segment that could not be submitted, so waiting for its command buffer reports the error.
pub fn failed_segment(error: Error) -> oneshot::Receiver<Result<Option<VkSegmentTiming>, Error>> {
    let (sender, receiver) = oneshot::channel();
    let _ = sender.send(Err(error));
    receiver
}
