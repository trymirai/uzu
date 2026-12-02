use std::{ffi::CStr, ops::RangeInclusive, time::Duration};

use ash::{amd, arm, ext, khr, nv, vk};
use bitflags::bitflags;

use crate::backends::vulkan::{
    VkContextError, VkCooperativeMatrix2Features, VkCooperativeMatrixConversionFeaturesQcom, VkDeviceRejection,
    VkDeviceRejectionReason, VkKernelError, VkMissingCapability, VkShaderBfloat16Features,
    gpu_types::{attention_gemm::ATTENTION_GEMM_SHARED_BYTES, delta_net::DELTA_NET_CHUNKED_SHARED_BYTES},
};

// The Vulkan version the backend is written against, for the instance, the allocator and device selection.
pub const API_VERSION: u32 = vk::API_VERSION_1_3;
// The largest workgroup any kernel uses: normalization and sampling run 1024 invocations.
const REQUIRED_WORK_GROUP_INVOCATIONS: u32 = 1024;
// The kernels' fixed shared memory fits in 32 KiB: the two largest totals are asserted below, and matmul staging is
// planned against the device's own limit.
const REQUIRED_SHARED_MEMORY: u32 = 32 * 1024;
// The bindings generator rejects push-constant blocks over 256 bytes (build/vulkan/bindgen.rs), and Vulkan 1.3
// guarantees only 128.
const REQUIRED_PUSH_CONSTANTS: u32 = 256;
const _: () = assert!(
    ATTENTION_GEMM_SHARED_BYTES <= REQUIRED_SHARED_MEMORY && DELTA_NET_CHUNKED_SHARED_BYTES <= REQUIRED_SHARED_MEMORY
);

pub struct VkPhysicalDevice {
    pub handle: vk::PhysicalDevice,
    pub name: Box<str>,
    pub device_type: vk::PhysicalDeviceType,
    pub queue_family_index: u32,
    pub limits: VkDeviceLimits,
    pub capabilities: VkDeviceCapabilities,
    pub gpu_core_count: Option<u32>,
    pub memory_budget: bool,
}

impl VkPhysicalDevice {
    pub fn select(
        entry: &ash::Entry,
        instance: &ash::Instance,
    ) -> Result<Self, VkContextError> {
        let handles = unsafe { instance.enumerate_physical_devices() }.map_err(VkContextError::DeviceEnumeration)?;
        if handles.is_empty() {
            return Err(VkContextError::NoDevice);
        }
        let mut candidates = Vec::new();
        let mut rejections = Vec::new();
        for handle in handles {
            match Self::new(entry, instance, handle) {
                Ok(candidate) => candidates.push(candidate),
                Err(rejection) => rejections.push(rejection),
            }
        }
        candidates
            .into_iter()
            .min_by_key(|candidate| match candidate.device_type {
                vk::PhysicalDeviceType::DISCRETE_GPU => 0,
                vk::PhysicalDeviceType::INTEGRATED_GPU => 1,
                vk::PhysicalDeviceType::VIRTUAL_GPU => 2,
                vk::PhysicalDeviceType::CPU => 3,
                vk::PhysicalDeviceType::OTHER => 4,
                _ => 5,
            })
            .ok_or_else(|| VkContextError::NoSuitableDevice(rejections.into()))
    }

    fn new(
        entry: &ash::Entry,
        instance: &ash::Instance,
        physical_device: vk::PhysicalDevice,
    ) -> Result<Self, VkDeviceRejection> {
        let mut device_subgroup_properties = vk::PhysicalDeviceSubgroupProperties::default();
        let mut vk11properties = vk::PhysicalDeviceVulkan11Properties::default();
        let mut vk12properties = vk::PhysicalDeviceVulkan12Properties::default();
        let mut vk13properties = vk::PhysicalDeviceVulkan13Properties::default();
        let mut properties2 = vk::PhysicalDeviceProperties2::default()
            .push_next(&mut vk11properties)
            .push_next(&mut vk12properties)
            .push_next(&mut vk13properties)
            .push_next(&mut device_subgroup_properties);
        unsafe { instance.get_physical_device_properties2(physical_device, &mut properties2) }
        let properties = properties2.properties;
        let name: Box<str> = properties.device_name_as_c_str().unwrap_or_default().to_string_lossy().into();
        let reject = |reason| VkDeviceRejection {
            name: name.clone(),
            reason,
        };
        let extensions = unsafe { instance.enumerate_device_extension_properties(physical_device) }
            .map_err(|error| reject(VkDeviceRejectionReason::Query(error)))?;
        let has_extension = |name: &CStr| {
            extensions
                .iter()
                .any(|extension| extension.extension_name_as_c_str().is_ok_and(|extension| extension == name))
        };
        if properties.api_version < API_VERSION {
            return Err(reject(VkDeviceRejectionReason::ApiVersion {
                major: vk::api_version_major(properties.api_version),
                minor: vk::api_version_minor(properties.api_version),
            }));
        }
        let queue_families = unsafe { instance.get_physical_device_queue_family_properties(physical_device) };
        let Some(queue_family_index) =
            queue_families.iter().position(|family| family.queue_flags.contains(vk::QueueFlags::COMPUTE))
        else {
            return Err(reject(VkDeviceRejectionReason::NoComputeQueue));
        };

        let mut vk11features = vk::PhysicalDeviceVulkan11Features::default();
        let mut vk12features = vk::PhysicalDeviceVulkan12Features::default();
        let mut matrix_features = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default();
        let mut bfloat16_features = VkShaderBfloat16Features::default();
        let mut matrix2_features = VkCooperativeMatrix2Features::default();
        let mut qcom_coopmat_conversion_features = VkCooperativeMatrixConversionFeaturesQcom::default();
        let mut features2 =
            vk::PhysicalDeviceFeatures2::default().push_next(&mut vk11features).push_next(&mut vk12features);
        let matrix_extension = has_extension(khr::cooperative_matrix::NAME);
        if matrix_extension {
            features2 = features2.push_next(&mut matrix_features);
        }
        let matrix2_extension = has_extension(VkCooperativeMatrix2Features::EXTENSION_NAME);
        if matrix2_extension {
            features2 = features2.push_next(&mut matrix2_features);
        }
        let bfloat16_extension = has_extension(VkShaderBfloat16Features::EXTENSION_NAME);
        if bfloat16_extension {
            features2 = features2.push_next(&mut bfloat16_features);
        }
        let qcom_coopmat_conversion_extension =
            has_extension(VkCooperativeMatrixConversionFeaturesQcom::EXTENSION_NAME);
        if qcom_coopmat_conversion_extension {
            features2 = features2.push_next(&mut qcom_coopmat_conversion_features);
        }
        unsafe { instance.get_physical_device_features2(physical_device, &mut features2) }
        let shader_int16 = features2.features.shader_int16;
        let subgroup_operations = device_subgroup_properties.supported_operations;
        // Vulkan 1.3 mandates every other feature that `create_device` enables.
        let features = [
            ("shaderInt8", vk12features.shader_int8 == vk::TRUE),
            ("shaderInt16", shader_int16 == vk::TRUE),
            ("storageBuffer8BitAccess", vk12features.storage_buffer8_bit_access == vk::TRUE),
            ("storageBuffer16BitAccess", vk11features.storage_buffer16_bit_access == vk::TRUE),
            ("shaderFloat16", vk12features.shader_float16 == vk::TRUE),
            ("shaderRoundingModeRTEFloat16", vk12properties.shader_rounding_mode_rte_float16 == vk::TRUE),
            ("shaderRoundingModeRTEFloat32", vk12properties.shader_rounding_mode_rte_float32 == vk::TRUE),
            (
                "shaderSignedZeroInfNanPreserveFloat16",
                vk12properties.shader_signed_zero_inf_nan_preserve_float16 == vk::TRUE,
            ),
            (
                "shaderSignedZeroInfNanPreserveFloat32",
                vk12properties.shader_signed_zero_inf_nan_preserve_float32 == vk::TRUE,
            ),
            ("subgroup arithmetic operations", subgroup_operations.contains(vk::SubgroupFeatureFlags::ARITHMETIC)),
            ("subgroup ballot operations", subgroup_operations.contains(vk::SubgroupFeatureFlags::BALLOT)),
            ("subgroup shuffle operations", subgroup_operations.contains(vk::SubgroupFeatureFlags::SHUFFLE)),
        ];
        let required_limits = [
            (
                "maxComputeWorkGroupInvocations",
                properties.limits.max_compute_work_group_invocations,
                REQUIRED_WORK_GROUP_INVOCATIONS,
            ),
            (
                "maxComputeWorkGroupSize.x",
                properties.limits.max_compute_work_group_size[0],
                REQUIRED_WORK_GROUP_INVOCATIONS,
            ),
            ("maxComputeSharedMemorySize", properties.limits.max_compute_shared_memory_size, REQUIRED_SHARED_MEMORY),
            ("maxPushConstantsSize", properties.limits.max_push_constants_size, REQUIRED_PUSH_CONSTANTS),
        ];
        let missing = features
            .into_iter()
            .filter(|&(_, supported)| !supported)
            .map(|(feature, _)| VkMissingCapability::Feature(feature))
            .chain(required_limits.into_iter().filter(|&(_, actual, required)| actual < required).map(
                |(name, actual, required)| VkMissingCapability::Limit {
                    name,
                    required,
                    actual,
                },
            ))
            .collect::<Box<[_]>>();
        if !missing.is_empty() {
            return Err(reject(VkDeviceRejectionReason::Missing(missing)));
        }

        let limits = VkDeviceLimits {
            max_work_group_count: properties.limits.max_compute_work_group_count,
            max_work_group_size: properties.limits.max_compute_work_group_size,
            max_work_group_invocations: properties.limits.max_compute_work_group_invocations,
            max_work_group_subgroups: vk13properties.max_compute_workgroup_subgroups,
            max_shared_memory_size: properties.limits.max_compute_shared_memory_size,
            subgroup_size: device_subgroup_properties.subgroup_size,
            requirable_subgroup_sizes: vk13properties
                .required_subgroup_size_stages
                .contains(vk::ShaderStageFlags::COMPUTE)
                .then_some(vk13properties.min_subgroup_size..=vk13properties.max_subgroup_size),
            max_buffer_size: vk13properties.max_buffer_size,
            max_memory_allocation_size: vk11properties.max_memory_allocation_size,
            timestamp_period: properties.limits.timestamp_period,
            timestamp_valid_bits: queue_families[queue_family_index].timestamp_valid_bits,
        };
        let matrices = matrix_extension && matrix_features.cooperative_matrix == vk::TRUE;
        let matrix_instance = khr::cooperative_matrix::Instance::new(entry, instance);
        let shapes = if matrices {
            unsafe { matrix_instance.get_physical_device_cooperative_matrix_properties(physical_device) }
                .map_err(|error| reject(VkDeviceRejectionReason::Query(error)))?
        } else {
            Vec::new()
        };
        let supports_shape =
            |m: u32, n: u32, k: u32, input: vk::ComponentTypeKHR, accumulator: vk::ComponentTypeKHR| {
                shapes.iter().any(|matrix| {
                    (matrix.m_size, matrix.n_size, matrix.k_size) == (m, n, k)
                        && (matrix.a_type, matrix.b_type) == (input, input)
                        && (matrix.c_type, matrix.result_type) == (accumulator, accumulator)
                        && matrix.scope == vk::ScopeKHR::SUBGROUP
                        && matrix.saturating_accumulation == vk::FALSE
                })
            };
        let supports = |depth: u32, input: vk::ComponentTypeKHR, accumulator: vk::ComponentTypeKHR| {
            supports_shape(16, 16, depth, input, accumulator)
        };
        let int8_k32 = supports(32, vk::ComponentTypeKHR::SINT8, vk::ComponentTypeKHR::SINT32);
        let int8_k16 = supports(16, vk::ComponentTypeKHR::SINT8, vk::ComponentTypeKHR::SINT32);
        // This driver's shader compiler rejects or miscompiles SPV_KHR_bfloat16 code, so its devices use the
        // emulated bf16 modules.
        let bf16_type = bfloat16_extension
            && bfloat16_features.shader_bfloat16_type == vk::TRUE
            && vk12properties.driver_id != vk::DriverId::QUALCOMM_PROPRIETARY;
        let signed_dot_product = vk13properties.integer_dot_product4x8_bit_packed_signed_accelerated == vk::TRUE;
        let unsigned_dot_product =
            vk13properties.integer_dot_product4x8_bit_packed_unsigned_accelerated == vk::TRUE && !signed_dot_product;
        let subgroup_64 = limits.subgroup_size_requirable(64);
        let qcom_conversion = qcom_coopmat_conversion_extension
            && qcom_coopmat_conversion_features.cooperative_matrix_conversion == vk::TRUE;
        let qcom_coopmat_int8 = subgroup_64
            && qcom_conversion
            && [16, 32, 64]
                .into_iter()
                .all(|n| supports_shape(64, n, 32, vk::ComponentTypeKHR::SINT8, vk::ComponentTypeKHR::SINT32));
        let qcom_coopmat_fp = subgroup_64
            && qcom_conversion
            && [16, 32, 64]
                .into_iter()
                .all(|n| supports_shape(64, n, 16, vk::ComponentTypeKHR::FLOAT16, vk::ComponentTypeKHR::FLOAT32));
        let fp16_tensor_cores = supports(16, vk::ComponentTypeKHR::FLOAT16, vk::ComponentTypeKHR::FLOAT32);
        let capabilities = [
            (VkDeviceCapabilities::SUBGROUP_SIZE_32, limits.subgroup_size_requirable(32)),
            (VkDeviceCapabilities::BF16_TYPE, bf16_type),
            (
                VkDeviceCapabilities::BF16_TENSOR_CORES,
                bf16_type
                    && bfloat16_features.shader_bfloat16_cooperative_matrix == vk::TRUE
                    && supports(16, VkShaderBfloat16Features::COMPONENT_TYPE, vk::ComponentTypeKHR::FLOAT32),
            ),
            (VkDeviceCapabilities::INT8_TENSOR_CORES_K32, int8_k32),
            (VkDeviceCapabilities::INT8_TENSOR_CORES_K16, int8_k16),
            (
                VkDeviceCapabilities::INT8_ELEMENT_FOLD,
                int8_k32 && matrix2_extension && matrix2_features.cooperative_matrix_per_element_operations == vk::TRUE,
            ),
            (VkDeviceCapabilities::UNSIGNED_DOT_PRODUCT, unsigned_dot_product),
            (VkDeviceCapabilities::SUBGROUP_SIZE_64, subgroup_64),
            (VkDeviceCapabilities::FP16_TENSOR_CORES, fp16_tensor_cores),
            (VkDeviceCapabilities::SIGNED_DOT_PRODUCT, signed_dot_product),
            (VkDeviceCapabilities::QCOM_COOPMAT_INT8, qcom_coopmat_int8),
            (VkDeviceCapabilities::QCOM_COOPMAT_FP, qcom_coopmat_fp),
        ]
        .into_iter()
        .filter_map(|(capability, supported)| supported.then_some(capability))
        .collect();
        Ok(Self {
            handle: physical_device,
            name,
            device_type: properties.device_type,
            queue_family_index: queue_family_index as u32,
            limits,
            capabilities,
            gpu_core_count: gpu_core_count(instance, physical_device, has_extension),
            memory_budget: has_extension(ext::memory_budget::NAME),
        })
    }

    pub fn create_device(
        &self,
        instance: &ash::Instance,
    ) -> Result<ash::Device, VkContextError> {
        let queue_priorities = [1.0_f32];
        let queue_create_info = vk::DeviceQueueCreateInfo::default()
            .queue_family_index(self.queue_family_index)
            .queue_priorities(&queue_priorities);

        let bf16_type = self.capabilities.contains(VkDeviceCapabilities::BF16_TYPE);
        let qcom_conversion = self
            .capabilities
            .intersects(VkDeviceCapabilities::QCOM_COOPMAT_INT8 | VkDeviceCapabilities::QCOM_COOPMAT_FP);
        let matrices = self.capabilities.intersects(
            VkDeviceCapabilities::BF16_TENSOR_CORES
                | VkDeviceCapabilities::FP16_TENSOR_CORES
                | VkDeviceCapabilities::INT8_TENSOR_CORES
                | VkDeviceCapabilities::QCOM_COOPMAT_INT8
                | VkDeviceCapabilities::QCOM_COOPMAT_FP,
        );
        let element_fold = self.capabilities.contains(VkDeviceCapabilities::INT8_ELEMENT_FOLD);
        let mut device_extensions = Vec::new();
        if matrices {
            device_extensions.push(khr::cooperative_matrix::NAME.as_ptr());
        }
        if bf16_type {
            device_extensions.push(VkShaderBfloat16Features::EXTENSION_NAME.as_ptr());
        }
        if element_fold {
            device_extensions.push(VkCooperativeMatrix2Features::EXTENSION_NAME.as_ptr());
        }
        if qcom_conversion {
            device_extensions.push(VkCooperativeMatrixConversionFeaturesQcom::EXTENSION_NAME.as_ptr());
        }
        if self.memory_budget {
            device_extensions.push(ext::memory_budget::NAME.as_ptr());
        }

        let vk10_features = vk::PhysicalDeviceFeatures::default().shader_int16(true);
        let mut vk11_features = vk::PhysicalDeviceVulkan11Features::default().storage_buffer16_bit_access(true);
        let mut vk12_features = vk::PhysicalDeviceVulkan12Features::default()
            .shader_int8(true)
            .storage_buffer8_bit_access(true)
            .shader_float16(true)
            .shader_subgroup_extended_types(true)
            .buffer_device_address(true)
            .vulkan_memory_model(true)
            .vulkan_memory_model_device_scope(true)
            .host_query_reset(true);
        let mut vk13_features = vk::PhysicalDeviceVulkan13Features::default()
            .maintenance4(true)
            .synchronization2(true)
            .subgroup_size_control(true)
            .compute_full_subgroups(true)
            .shader_integer_dot_product(true);

        // Declared here so they outlive the create info that borrows them, and filled only when chained.
        let mut matrix_features;
        let mut bfloat16_features;
        let mut matrix2_features;
        let mut qcom_coopmat_conversion_features;
        let mut device_create_info = vk::DeviceCreateInfo::default()
            .queue_create_infos(std::slice::from_ref(&queue_create_info))
            .enabled_extension_names(&device_extensions)
            .enabled_features(&vk10_features)
            .push_next(&mut vk11_features)
            .push_next(&mut vk12_features)
            .push_next(&mut vk13_features);
        if matrices {
            matrix_features = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default().cooperative_matrix(true);
            device_create_info = device_create_info.push_next(&mut matrix_features);
        }
        if bf16_type {
            bfloat16_features = VkShaderBfloat16Features::default();
            bfloat16_features.shader_bfloat16_type = vk::TRUE;
            bfloat16_features.shader_bfloat16_cooperative_matrix =
                self.capabilities.contains(VkDeviceCapabilities::BF16_TENSOR_CORES).into();
            device_create_info = device_create_info.push_next(&mut bfloat16_features);
        }
        if element_fold {
            matrix2_features = VkCooperativeMatrix2Features::default();
            matrix2_features.cooperative_matrix_per_element_operations = vk::TRUE;
            device_create_info = device_create_info.push_next(&mut matrix2_features);
        }
        if qcom_conversion {
            qcom_coopmat_conversion_features = VkCooperativeMatrixConversionFeaturesQcom::default();
            qcom_coopmat_conversion_features.cooperative_matrix_conversion = vk::TRUE;
            device_create_info = device_create_info.push_next(&mut qcom_coopmat_conversion_features);
        }
        unsafe { instance.create_device(self.handle, &device_create_info, None) }.map_err(VkContextError::DeviceCreate)
    }
}

// Streaming multiprocessors, compute units or shader cores, where the vendor reports them.
fn gpu_core_count(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    has_extension: impl Fn(&CStr) -> bool,
) -> Option<u32> {
    let mut nvidia = vk::PhysicalDeviceShaderSMBuiltinsPropertiesNV::default();
    let mut amd = vk::PhysicalDeviceShaderCoreProperties2AMD::default();
    let mut arm = vk::PhysicalDeviceShaderCoreBuiltinsPropertiesARM::default();
    let mut properties = vk::PhysicalDeviceProperties2::default();
    if has_extension(nv::shader_sm_builtins::NAME) {
        properties = properties.push_next(&mut nvidia);
    }
    if has_extension(amd::shader_core_properties2::NAME) {
        properties = properties.push_next(&mut amd);
    }
    if has_extension(arm::shader_core_builtins::NAME) {
        properties = properties.push_next(&mut arm);
    }
    unsafe { instance.get_physical_device_properties2(physical_device, &mut properties) }
    // A struct that was not queried keeps its zero default.
    [nvidia.shader_sm_count, amd.active_compute_unit_count, arm.shader_core_count].into_iter().find(|&count| count > 0)
}

pub struct VkDeviceLimits {
    pub max_work_group_count: [u32; 3],
    pub max_work_group_size: [u32; 3],
    pub max_work_group_invocations: u32,
    pub max_work_group_subgroups: u32,
    pub max_shared_memory_size: u32,
    pub subgroup_size: u32,
    pub requirable_subgroup_sizes: Option<RangeInclusive<u32>>,
    pub max_buffer_size: u64,
    pub max_memory_allocation_size: u64,
    // Nanoseconds per timestamp tick, and how many low bits of a timestamp the compute queue writes (0: none).
    pub timestamp_period: f32,
    pub timestamp_valid_bits: u32,
}

impl VkDeviceLimits {
    // The time between two timestamps of the compute queue, which wrap at its valid bits.
    pub fn timestamp_duration(
        &self,
        from: u64,
        to: u64,
    ) -> Duration {
        let ticks = to.wrapping_sub(from) & (u64::MAX >> (64 - self.timestamp_valid_bits));
        Duration::from_secs_f64(ticks as f64 * f64::from(self.timestamp_period) * 1e-9)
    }

    pub fn subgroup_size_requirable(
        &self,
        size: u32,
    ) -> bool {
        self.requirable_subgroup_sizes.as_ref().is_some_and(|sizes| sizes.contains(&size))
    }

    pub fn check_work_group(
        &self,
        kernel: &'static str,
        size: [u32; 3],
        subgroup_size: Option<u32>,
    ) -> Result<(), VkKernelError> {
        assert!(!size.contains(&0), "{kernel}: work group {size:?} has a zero dimension");
        let invocations = size.iter().product::<u32>();
        if size.iter().zip(self.max_work_group_size).any(|(&size, limit)| size > limit)
            || invocations > self.max_work_group_invocations
        {
            return Err(VkKernelError::WorkGroupSize {
                kernel,
                size,
                limit: self.max_work_group_size,
                invocations: self.max_work_group_invocations,
            });
        }
        if let Some(subgroup_size) = subgroup_size
            && (!size[0].is_multiple_of(subgroup_size)
                || invocations.div_ceil(subgroup_size) > self.max_work_group_subgroups)
        {
            return Err(VkKernelError::KernelPrecondition {
                kernel,
                condition: "a workgroup of whole subgroups of its required size, within maxComputeWorkgroupSubgroups",
            });
        }
        Ok(())
    }
}

bitflags! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub struct VkDeviceCapabilities: u32 {
        const SUBGROUP_SIZE_32 = 1 << 0;
        const BF16_TENSOR_CORES = 1 << 1;
        const INT8_TENSOR_CORES_K32 = 1 << 2;
        const INT8_TENSOR_CORES_K16 = 1 << 3;
        const INT8_TENSOR_CORES = Self::INT8_TENSOR_CORES_K32.bits() | Self::INT8_TENSOR_CORES_K16.bits();
        const INT8_ELEMENT_FOLD = 1 << 4;
        const UNSIGNED_DOT_PRODUCT = 1 << 5;
        const BF16_TYPE = 1 << 6;
        const SUBGROUP_SIZE_64 = 1 << 7;
        const SIGNED_DOT_PRODUCT = 1 << 8;
        const QCOM_COOPMAT_INT8 = 1 << 9;
        const QCOM_COOPMAT_FP = 1 << 10;
        const FP16_TENSOR_CORES = 1 << 11;
    }
}
