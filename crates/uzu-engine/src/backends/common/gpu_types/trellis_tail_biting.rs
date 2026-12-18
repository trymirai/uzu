use bytemuck::NoUninit;

#[derive(Clone, Copy, Debug, NoUninit)]
#[repr(C)]
pub struct TailBitingParams {
    pub center: f32,
    pub code_scale: f32,
}

pub const HASH: [u32; 4] = [0x229C08B7, 0x1721C301, 0x1CBE79B1, 0xEF93FDED];
pub const NIBBLES: [u32; 4] = [0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423];
pub const SECOND: [u32; 4] = [0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37];
