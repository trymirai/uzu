use bitflags::bitflags;

bitflags! {
    #[repr(transparent)]
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub struct DeviceCapabilities: u32 {
        const GLOBAL_BUFFERS_CPU_ACCESSIBLE = 1 << 0;
        const SPARSE_BUFFERS = 1 << 1;
        /// The GPU multiplies matrices in a dedicated unit (the MXU of Apple M5 and newer), which kernels written for
        /// that unit alone require.
        const MATRIX_UNIT = 1 << 2;
    }
}
