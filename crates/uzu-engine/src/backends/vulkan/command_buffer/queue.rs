use std::{
    sync::{Arc, mpsc},
    thread::JoinHandle,
    time::Instant,
};

use ash::vk;
use futures::channel::oneshot;
use parking_lot::{Condvar, Mutex};

use crate::backends::{
    common::allocator::{bump::BumpAllocator, pool::PoolAllocation},
    vulkan::{
        Error, VkBuffer, VkCommandBufferCompleted, VkContextError, VkDevice, VkHostBuffer, VkPipelines,
        VkTimestampRecorder,
    },
};

const STAGING_BUDGET: usize = 64 << 20;

struct InFlightBatch {
    timeline_value: u64,
    submitted_at: Instant,
    staging_bytes: usize,
    pools: Vec<VkCommandPool>,
    buffers: Vec<Arc<VkBuffer>>,
    uploads: BumpAllocator<PoolAllocation<VkHostBuffer>>,
    timestamps: Option<VkTimestampRecorder>,
    sender: oneshot::Sender<Result<VkCommandBufferCompleted, Error>>,
}

struct ReapState {
    reaped_timeline: u64,
    submitted_timeline: u64,
    staging_bytes: usize,
    poisoned: Option<vk::Result>,
}

// Lock ordering: `submit_lock` -> `reap` -> `idle_pools` (waiter never takes `reap` when locking `idle_pools`).
struct QueueShared {
    device: Arc<VkDevice>,
    pipelines: Arc<VkPipelines>,
    semaphore: vk::Semaphore,
    idle_pools: Mutex<Vec<VkCommandPool>>,
    reap: Mutex<ReapState>,
    reaped_cv: Condvar,
    submit_lock: Mutex<vk::Queue>,
}

pub struct VkCommandQueue {
    shared: Arc<QueueShared>,
    sender: Option<mpsc::Sender<InFlightBatch>>,
    waiter: Option<JoinHandle<()>>,
}

impl VkCommandQueue {
    pub fn new(
        device: Arc<VkDevice>,
        pipelines: Arc<VkPipelines>,
    ) -> Result<Self, Error> {
        let mut type_info =
            vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE).initial_value(0);
        let semaphore_info = vk::SemaphoreCreateInfo::default().push_next(&mut type_info);
        let semaphore = unsafe { device.create_semaphore(&semaphore_info, None) }?;
        let queue = unsafe { device.get_device_queue(device.physical_device.queue_family_index, 0) };
        let shared = Arc::new(QueueShared {
            device,
            pipelines,
            semaphore,
            idle_pools: Mutex::new(Vec::new()),
            reap: Mutex::new(ReapState {
                reaped_timeline: 0,
                submitted_timeline: 0,
                staging_bytes: 0,
                poisoned: None,
            }),
            reaped_cv: Condvar::new(),
            submit_lock: Mutex::new(queue),
        });
        let (sender, receiver) = mpsc::channel();
        let waiter_shared = shared.clone();
        let waiter = std::thread::Builder::new()
            .name("vulkan-waiter".into())
            .spawn(move || waiter_loop(waiter_shared, receiver))
            .map_err(|error| {
                unsafe { shared.device.destroy_semaphore(shared.semaphore, None) };
                VkContextError::WaiterThreadSpawn(error)
            })?;
        Ok(Self {
            shared,
            sender: Some(sender),
            waiter: Some(waiter),
        })
    }

    // Returns a pool whose command buffer is recording.
    pub fn acquire(&self) -> Result<VkCommandPool, vk::Result> {
        if let Some(error) = self.shared.reap.lock().poisoned {
            return Err(error);
        }
        let idle = self.shared.idle_pools.lock().pop();
        let pool = match idle {
            Some(pool) => pool,
            None => VkCommandPool::new(&self.shared.device)?,
        };
        let begin_info = vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        let begun = unsafe {
            self.shared
                .device
                .reset_command_pool(pool.handle, vk::CommandPoolResetFlags::empty())
                .and_then(|()| self.shared.device.begin_command_buffer(pool.command_buffer, &begin_info))
        };
        if let Err(error) = begun {
            pool.destroy(&self.shared.device);
            return Err(error);
        }
        if let Some(timestamps) = pool.timestamps {
            unsafe {
                self.shared.device.reset_query_pool(timestamps, 0, 2);
                self.shared.device.cmd_write_timestamp2(
                    pool.command_buffer,
                    vk::PipelineStageFlags2::BOTTOM_OF_PIPE,
                    timestamps,
                    0,
                );
            }
        }
        Ok(pool)
    }

    // Submits each slice via its own `vkQueueSubmit2` for per-slice TDR preemption boundaries,
    // signaling monotonically increasing values on the shared timeline semaphore.
    // A recording or submission error poisons the queue, so callers that drop the receiver still see it on the
    // next acquire, submit or wait.
    pub fn submit(
        &self,
        mut slices: Vec<VkCommandPool>,
        buffers: Vec<Arc<VkBuffer>>,
        uploads: BumpAllocator<PoolAllocation<VkHostBuffer>>,
        timestamps: Option<VkTimestampRecorder>,
        staging_bytes: usize,
        recording_error: Option<vk::Result>,
    ) -> Result<oneshot::Receiver<Result<VkCommandBufferCompleted, Error>>, vk::Result> {
        let queue = self.shared.submit_lock.lock();
        let mut timeline_value = {
            let mut reap = self.shared.reap.lock();
            if let Some(error) = reap.poisoned.or(recording_error) {
                reap.poisoned = Some(error);
                self.recycle(slices);
                return Err(error);
            }
            reap.submitted_timeline
        };
        let submitted_at = Instant::now();
        let mut submitted = 0;
        let mut failure = None;
        for pool in &slices {
            let cmd = [vk::CommandBufferSubmitInfo::default().command_buffer(pool.command_buffer)];
            let signal = [vk::SemaphoreSubmitInfo::default()
                .semaphore(self.shared.semaphore)
                .value(timeline_value + 1)
                .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)];
            let submit = [vk::SubmitInfo2::default().command_buffer_infos(&cmd).signal_semaphore_infos(&signal)];
            if let Err(error) = unsafe { self.shared.device.queue_submit2(*queue, &submit, vk::Fence::null()) } {
                failure = Some(error);
                break;
            }
            timeline_value += 1;
            submitted += 1;
        }
        // On failure the receiver is dropped before the batch is sent, so the waiter only releases the submitted
        // slices and never reads timestamps of unsubmitted ones.
        let (sender, receiver) = oneshot::channel();
        let result = match failure {
            None => Ok(receiver),
            Some(error) => {
                drop(receiver);
                self.recycle(slices.split_off(submitted));
                Err(error)
            },
        };
        {
            let mut reap = self.shared.reap.lock();
            if let Some(error) = failure {
                reap.poisoned.get_or_insert(error);
            }
            reap.submitted_timeline = timeline_value;
            reap.staging_bytes += staging_bytes;
        }
        let batch = InFlightBatch {
            timeline_value,
            submitted_at,
            staging_bytes,
            pools: slices,
            buffers,
            uploads,
            timestamps,
            sender,
        };
        self.sender
            .as_ref()
            .expect("sender lives until queue drop")
            .send(batch)
            .expect("the waiter exits only after poisoning the queue, which stops submits");
        result
    }

    pub fn wait_for_reap(&self) -> Result<(), vk::Result> {
        let mut reap = self.shared.reap.lock();
        let target = reap.submitted_timeline;
        while reap.reaped_timeline < target && reap.poisoned.is_none() {
            self.shared.reaped_cv.wait(&mut reap);
        }
        reap.poisoned.map_or(Ok(()), Err)
    }

    pub fn wait_for_staging_budget(
        &self,
        size: usize,
    ) -> Result<(), vk::Result> {
        let mut reap = self.shared.reap.lock();
        while reap.staging_bytes > 0
            && reap.staging_bytes.saturating_add(size) > STAGING_BUDGET
            && reap.poisoned.is_none()
        {
            self.shared.reaped_cv.wait(&mut reap);
        }
        reap.poisoned.map_or(Ok(()), Err)
    }

    pub fn recycle(
        &self,
        pools: impl IntoIterator<Item = VkCommandPool>,
    ) {
        self.shared.idle_pools.lock().extend(pools);
    }
}

impl Drop for VkCommandQueue {
    fn drop(&mut self) {
        drop(self.sender.take());
        if let Some(waiter) = self.waiter.take() {
            let _ = waiter.join();
        }
        for pool in std::mem::take(&mut *self.shared.idle_pools.lock()) {
            pool.destroy(&self.shared.device);
        }
        unsafe { self.shared.device.destroy_semaphore(self.shared.semaphore, None) };
    }
}

fn waiter_loop(
    shared: Arc<QueueShared>,
    receiver: mpsc::Receiver<InFlightBatch>,
) {
    let mut ready = Vec::new();
    for first in receiver.iter() {
        ready.push(first);
        while let Ok(next) = receiver.try_recv() {
            ready.push(next);
        }
        let target = ready.last().expect("ready holds at least one batch").timeline_value;
        let wait_info = vk::SemaphoreWaitInfo::default()
            .semaphores(std::slice::from_ref(&shared.semaphore))
            .values(std::slice::from_ref(&target));
        match unsafe { shared.device.wait_semaphores(&wait_info, u64::MAX) } {
            Ok(()) => {
                let completed_at = Instant::now();
                let mut freed_staging = 0usize;
                for batch in ready.drain(..) {
                    freed_staging += batch.staging_bytes;
                    // Batches whose receiver was dropped skip reading their timestamps.
                    let outcome = (!batch.sender.is_canceled()).then(|| {
                        VkCommandBufferCompleted::new(
                            &batch.pools,
                            batch.timestamps,
                            &shared.device,
                            batch.submitted_at,
                            completed_at,
                        )
                    });
                    shared.idle_pools.lock().extend(batch.pools);
                    // Drop retained buffers and upload pages outside locks so VMA frees memory before waking waiters.
                    drop((batch.buffers, batch.uploads));
                    if let Some(result) = outcome {
                        let _ = batch.sender.send(result);
                    }
                }
                let idle = {
                    let mut reap = shared.reap.lock();
                    reap.staging_bytes -= freed_staging;
                    reap.reaped_timeline = target;
                    shared.reaped_cv.notify_all();
                    reap.reaped_timeline == reap.submitted_timeline
                };
                if idle {
                    shared.pipelines.save();
                }
            },
            Err(error) => {
                let queue = shared.submit_lock.lock();
                {
                    let mut reap = shared.reap.lock();
                    reap.poisoned = Some(error);
                    reap.staging_bytes = 0;
                    shared.reaped_cv.notify_all();
                }
                let idled = unsafe { shared.device.queue_wait_idle(*queue) };
                let safe_to_destroy = idled.is_ok() || error == vk::Result::ERROR_DEVICE_LOST;
                for batch in ready.drain(..).chain(receiver.try_iter()) {
                    let _ = batch.sender.send(Err(error.into()));
                    if safe_to_destroy {
                        for pool in batch.pools {
                            pool.destroy(&shared.device);
                        }
                    } else {
                        std::mem::forget((batch.pools, batch.buffers, batch.uploads, batch.timestamps));
                    }
                }
                return;
            },
        }
    }
}

// A command pool with its one primary command buffer and optional 2-query start/end timestamp pool.
pub struct VkCommandPool {
    handle: vk::CommandPool,
    command_buffer: vk::CommandBuffer,
    timestamps: Option<vk::QueryPool>,
}

impl VkCommandPool {
    fn new(device: &VkDevice) -> Result<Self, vk::Result> {
        let pool_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(device.physical_device.queue_family_index)
            .flags(vk::CommandPoolCreateFlags::TRANSIENT);
        let handle = unsafe { device.create_command_pool(&pool_info, None) }?;
        let buffer_info = vk::CommandBufferAllocateInfo::default()
            .command_pool(handle)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        let command_buffer = unsafe { device.allocate_command_buffers(&buffer_info) }
            .inspect_err(|_| unsafe { device.destroy_command_pool(handle, None) })?[0];
        let timestamps = if device.physical_device.limits.supports_timestamps() {
            let query_info = vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(2);
            Some(
                unsafe { device.create_query_pool(&query_info, None) }
                    .inspect_err(|_| unsafe { device.destroy_command_pool(handle, None) })?,
            )
        } else {
            None
        };
        Ok(Self {
            handle,
            command_buffer,
            timestamps,
        })
    }

    pub fn command_buffer(&self) -> vk::CommandBuffer {
        self.command_buffer
    }

    pub fn end(
        &self,
        device: &ash::Device,
    ) -> Result<(), vk::Result> {
        if let Some(timestamps) = self.timestamps {
            unsafe {
                device.cmd_write_timestamp2(
                    self.command_buffer,
                    vk::PipelineStageFlags2::BOTTOM_OF_PIPE,
                    timestamps,
                    1,
                );
            }
        }
        unsafe { device.end_command_buffer(self.command_buffer) }
    }

    // Start and end ticks of the slice, when the device supports timestamps.
    pub fn timing(
        &self,
        device: &ash::Device,
    ) -> Result<Option<[u64; 2]>, vk::Result> {
        let Some(timestamps) = self.timestamps else {
            return Ok(None);
        };
        let mut ticks = [0u64; 2];
        unsafe {
            device.get_query_pool_results(
                timestamps,
                0,
                &mut ticks,
                vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
            )
        }?;
        Ok(Some(ticks))
    }

    fn destroy(
        self,
        device: &ash::Device,
    ) {
        unsafe {
            if let Some(timestamps) = self.timestamps {
                device.destroy_query_pool(timestamps, None);
            }
            device.destroy_command_pool(self.handle, None);
        }
    }
}
