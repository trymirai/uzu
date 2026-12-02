use ash::vk;

use crate::{
    backends::{common::kernel::matmul::MatmulOutputError, vulkan::API_VERSION},
    data_type::DataType,
};

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("operation is not supported")]
    NotSupported,
    #[error(transparent)]
    Context(#[from] VkContextError),
    #[error(transparent)]
    Buffer(#[from] VkBufferError),
    #[error(transparent)]
    Pipeline(#[from] VkPipelineError),
    #[error(transparent)]
    CommandBuffer(#[from] VkCommandBufferError),
    #[error(transparent)]
    Kernel(#[from] VkKernelError),
    #[error(transparent)]
    MatmulOutput(#[from] MatmulOutputError),
}

#[derive(Debug, thiserror::Error)]
pub enum VkBufferError {
    #[error("cannot allocate a buffer: {0}")]
    Allocation(#[source] vk::Result),
    #[error("a buffer of {size} bytes does not fit in memory{}", .available.map(|available| format!(" ({available} bytes available)")).unwrap_or_default())]
    DoesNotFit {
        size: u64,
        available: Option<u64>,
    },
    #[error("buffers must not be empty")]
    Empty,
    #[error("a buffer of {size} bytes exceeds the device limit of {limit} bytes")]
    TooLarge {
        size: u64,
        limit: u64,
    },
    #[error("cannot read the available system memory: {0}")]
    SystemMemory(#[source] std::io::Error),
}

#[derive(Debug, thiserror::Error)]
pub enum VkCommandBufferError {
    #[error("the completion thread stopped before the command buffer completed")]
    Wait,
    #[error("a GPU timestamp lies before the host clock's range")]
    TimestampRange,
    #[error(transparent)]
    Vulkan(#[from] vk::Result),
}

#[derive(Debug, thiserror::Error)]
pub enum VkContextError {
    #[error("cannot spawn the completion thread: {0}")]
    CompletionThreadSpawn(#[source] std::io::Error),

    #[error("cannot create the Vulkan device: {0}")]
    DeviceCreate(#[source] vk::Result),

    #[error("cannot load the Vulkan library: {0}")]
    EntryLoad(#[source] ash::LoadingError),

    #[error("cannot create the Vulkan instance: {0}")]
    InstanceCreate(#[source] vk::Result),

    #[error("cannot create the memory allocator: {0}")]
    MemoryAllocatorCreate(#[source] vk::Result),

    #[error("cannot enumerate Vulkan devices: {0}")]
    DeviceEnumeration(#[source] vk::Result),

    #[error("cannot enumerate Vulkan layers or instance extensions: {0}")]
    InstanceEnumeration(#[source] vk::Result),

    #[error("cannot create the debug messenger: {0}")]
    DebugMessengerCreate(#[source] vk::Result),

    #[error("the Vulkan driver reports no devices")]
    NoDevice,

    #[error("no Vulkan device can run the backend: {}", .0.iter().map(ToString::to_string).collect::<Vec<_>>().join("; "))]
    NoSuitableDevice(Box<[VkDeviceRejection]>),

    #[error("the Vulkan validation layer is not installed")]
    ValidationNotSupported,
}

#[derive(Debug, thiserror::Error)]
#[error("{name} {reason}")]
pub struct VkDeviceRejection {
    pub name: Box<str>,
    pub reason: VkDeviceRejectionReason,
}

#[derive(Debug, thiserror::Error)]
pub enum VkDeviceRejectionReason {
    #[error(
        "supports Vulkan {major}.{minor}, and the backend needs {}.{}",
        vk::api_version_major(API_VERSION),
        vk::api_version_minor(API_VERSION)
    )]
    ApiVersion {
        major: u32,
        minor: u32,
    },
    #[error("has no compute queue")]
    NoComputeQueue,
    #[error("lacks {}", .0.iter().map(ToString::to_string).collect::<Vec<_>>().join(", "))]
    Missing(Box<[VkMissingCapability]>),
    #[error("cannot be queried: {0}")]
    Query(#[source] vk::Result),
}

#[derive(Debug, thiserror::Error)]
pub enum VkMissingCapability {
    #[error("{0}")]
    Feature(&'static str),
    #[error("{name} {required} (has {actual})")]
    Limit {
        name: &'static str,
        required: u32,
        actual: u32,
    },
}

#[derive(Debug, thiserror::Error)]
pub enum VkPipelineError {
    #[error("compute pipelines cannot require subgroups of {0} invocations on this device")]
    SubgroupSize(u32),
    #[error(transparent)]
    Vulkan(#[from] vk::Result),
}

#[derive(Debug, thiserror::Error)]
pub enum VkKernelError {
    #[error("kernel {kernel} has no variant for {data_types:?} {values:?}")]
    KernelVariant {
        kernel: &'static str,
        data_types: Box<[DataType]>,
        values: Box<[u32]>,
    },
    #[error("kernel {kernel} requires {condition}")]
    KernelPrecondition {
        kernel: &'static str,
        condition: &'static str,
    },
    #[error("kernel {kernel}: work group {size:?} exceeds the device limit {limit:?} or {invocations} invocations")]
    WorkGroupSize {
        kernel: &'static str,
        size: [u32; 3],
        limit: [u32; 3],
        invocations: u32,
    },
}
