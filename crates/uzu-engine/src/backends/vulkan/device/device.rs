use std::{
    ffi::{CStr, c_void},
    mem::ManuallyDrop,
    ops::Deref,
};

use ash::{ext, vk};

use crate::backends::vulkan::{API_VERSION, VkContextError, VkPhysicalDevice};

const VK_LAYER_KHRONOS_VALIDATION: &CStr = c"VK_LAYER_KHRONOS_validation";

struct VkInstance {
    handle: ash::Instance,
    debug_messenger: Option<(ext::debug_utils::Instance, vk::DebugUtilsMessengerEXT)>,
    debug_labels: bool,
    // Kept last so the Vulkan loader library unloads only after `destroy_instance`.
    _entry: ash::Entry,
}

impl VkInstance {
    fn new(validation: bool) -> Result<Self, VkContextError> {
        let entry = unsafe { ash::Entry::load() }.map_err(VkContextError::EntryLoad)?;

        if validation {
            let available =
                unsafe { entry.enumerate_instance_layer_properties() }.map_err(VkContextError::InstanceEnumeration)?;
            if !available
                .iter()
                .any(|layer| layer.layer_name_as_c_str().is_ok_and(|name| name == VK_LAYER_KHRONOS_VALIDATION))
            {
                return Err(VkContextError::ValidationNotSupported);
            }
        }

        let available = unsafe { entry.enumerate_instance_extension_properties(None) }
            .map_err(VkContextError::InstanceEnumeration)?;
        let debug_labels = validation
            || available.iter().any(|extension| extension.extension_name_as_c_str() == Ok(vk::EXT_DEBUG_UTILS_NAME));
        let layers = validation.then(|| VK_LAYER_KHRONOS_VALIDATION.as_ptr());
        let extensions = debug_labels.then(|| vk::EXT_DEBUG_UTILS_NAME.as_ptr());

        let app_info = vk::ApplicationInfo::default().api_version(API_VERSION);
        let mut messenger_info = vk::DebugUtilsMessengerCreateInfoEXT::default()
            .message_severity(vk::DebugUtilsMessageSeverityFlagsEXT::ERROR)
            .message_type(
                vk::DebugUtilsMessageTypeFlagsEXT::GENERAL
                    | vk::DebugUtilsMessageTypeFlagsEXT::PERFORMANCE
                    | vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION,
            )
            .pfn_user_callback(Some(debug_message_callback));
        let mut instance_info = vk::InstanceCreateInfo::default()
            .application_info(&app_info)
            .enabled_extension_names(extensions.as_slice())
            .enabled_layer_names(layers.as_slice());
        if validation {
            instance_info = instance_info.push_next(&mut messenger_info);
        }
        let handle = unsafe { entry.create_instance(&instance_info, None) }.map_err(VkContextError::InstanceCreate)?;

        let mut instance = Self {
            handle,
            debug_messenger: None,
            debug_labels,
            _entry: entry,
        };
        if validation {
            let debug_utils = ext::debug_utils::Instance::new(&instance._entry, &instance.handle);
            let messenger = unsafe { debug_utils.create_debug_utils_messenger(&messenger_info, None) }
                .map_err(VkContextError::DebugMessengerCreate)?;
            instance.debug_messenger = Some((debug_utils, messenger));
        }
        Ok(instance)
    }
}

impl Drop for VkInstance {
    fn drop(&mut self) {
        unsafe {
            if let Some((debug_utils, messenger)) = self.debug_messenger.take() {
                debug_utils.destroy_debug_utils_messenger(messenger, None);
            }
            self.handle.destroy_instance(None);
        }
    }
}

unsafe extern "system" fn debug_message_callback(
    _message_severity: vk::DebugUtilsMessageSeverityFlagsEXT,
    message_type: vk::DebugUtilsMessageTypeFlagsEXT,
    p_callback_data: *const vk::DebugUtilsMessengerCallbackDataEXT,
    _p_user_data: *mut c_void,
) -> vk::Bool32 {
    // Validation runs only in tests; panicking across FFI aborts the test process with the message.
    let message = unsafe { CStr::from_ptr((*p_callback_data).p_message) };
    panic!("Vulkan validation {message_type:?}: {}", message.to_string_lossy())
}

// The logical device and what it is created from. Everything made from the device holds an `Arc` of this.
pub struct VkDevice {
    handle: ash::Device,
    pub memory_allocator: ManuallyDrop<vk_mem::Allocator>,
    pub debug_labels: Option<ext::debug_utils::Device>,
    pub physical_device: VkPhysicalDevice,
    _instance: VkInstance,
}

impl VkDevice {
    pub fn new(validation: bool) -> Result<Self, VkContextError> {
        let instance = VkInstance::new(validation)?;
        let physical_device = VkPhysicalDevice::select(&instance._entry, &instance.handle)?;
        let handle = physical_device.create_device(&instance.handle)?;
        let debug_labels = instance.debug_labels.then(|| ext::debug_utils::Device::new(&instance.handle, &handle));
        let mut allocator_info = vk_mem::AllocatorCreateInfo::new(&instance.handle, &handle, physical_device.handle);
        allocator_info.flags = vk_mem::AllocatorCreateFlags::BUFFER_DEVICE_ADDRESS;
        if physical_device.memory_budget {
            allocator_info.flags |= vk_mem::AllocatorCreateFlags::EXT_MEMORY_BUDGET;
        }
        allocator_info.vulkan_api_version = API_VERSION;
        let memory_allocator = unsafe { vk_mem::Allocator::new(allocator_info) }
            .inspect_err(|_| unsafe { handle.destroy_device(None) })
            .map_err(VkContextError::MemoryAllocatorCreate)?;
        Ok(Self {
            handle,
            memory_allocator: ManuallyDrop::new(memory_allocator),
            debug_labels,
            physical_device,
            _instance: instance,
        })
    }
}

impl Deref for VkDevice {
    type Target = ash::Device;

    fn deref(&self) -> &ash::Device {
        &self.handle
    }
}

impl Drop for VkDevice {
    fn drop(&mut self) {
        // The allocator frees its memory through the device, and `_instance` drops after this body.
        unsafe {
            ManuallyDrop::drop(&mut self.memory_allocator);
            self.handle.destroy_device(None);
        }
    }
}
