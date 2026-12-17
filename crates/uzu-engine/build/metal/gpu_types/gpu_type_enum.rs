use std::iter::once;

use itertools::Itertools;

use crate::common::gpu_types::{GpuTypeEnum, format_doc_comments};

pub fn gpu_type_gen_enum(gpu_type_enum: &GpuTypeEnum) -> anyhow::Result<String> {
    Ok(format_doc_comments(&gpu_type_enum.docs, "")
        .chain(once(format!("enum class {} : uint32_t {{", gpu_type_enum.name.as_ref())))
        .chain(gpu_type_enum.variants.iter().flat_map(|variant| {
            format_doc_comments(&variant.docs, "  ")
                .chain(once(format!("  {} = {},", variant.name, variant.discriminant)))
        }))
        .chain(once("};".into()))
        .join("\n"))
}
