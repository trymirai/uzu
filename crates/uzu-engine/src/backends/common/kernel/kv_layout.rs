use half::bf16;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KVLayout {
    pub head_dim: u32,
    pub num_kv_heads: u32,
    pub key_alignment: u32,
    pub backend_opaque_layout: u32,
}

impl KVLayout {
    pub fn new(
        head_dim: u32,
        num_kv_heads: u32,
        key_alignment: u32,
        backend_opaque_layout: u32,
    ) -> Self {
        Self {
            head_dim,
            num_kv_heads,
            key_alignment,
            backend_opaque_layout,
        }
    }

    pub fn buffer_sizes(
        &self,
        prefix: u32,
        suffix: u32,
    ) -> Option<(usize, usize)> {
        let keys = prefix.checked_add(suffix)?;
        let aligned_keys = keys.checked_next_multiple_of(self.key_alignment)? as usize;
        let heads = aligned_keys.checked_mul(self.num_kv_heads as usize)?;
        Some((heads.checked_mul(self.head_dim as usize)?, heads.checked_mul(size_of::<bf16>())?))
    }
}

#[derive(Clone, Copy)]
pub enum KVPlane {
    KeyCodes,
    ValueCodes,
    Scales,
}

impl KVPlane {
    pub fn row_bytes(
        self,
        layout: KVLayout,
    ) -> usize {
        layout.num_kv_heads as usize
            * match self {
                Self::Scales => size_of::<bf16>(),
                _ => layout.head_dim as usize,
            }
    }
}
