use bytemuck::NoUninit;

#[derive(Clone, Copy, Debug, NoUninit)]
#[repr(C)]
pub struct LogScalingParams {
    pub position_offset: u32,
    pub alpha: f32,
    pub position_floor: u32,
}

#[derive(Clone, Copy, Debug, NoUninit)]
#[repr(C)]
pub struct RelativeBiasParams {
    pub extent: u32,
    pub clip_threshold: f32,
    pub clip_epsilon: f32,
}
