use std::iter::once;

use itertools::Itertools;

use crate::{
    common::gpu_types::{GpuTypeOptionSet, format_doc_comments},
    metal::gpu_types::rust_to_metal,
};

/// Emit a Metal-side option-set as a struct wrapping the underlying primitive,
/// with named static constants for each flag and a `contains()` helper.
/// Implicit conversions from the underlying type allow a `uint32_t` function
/// constant to be passed where the struct is expected.
pub fn gpu_type_gen_option_set(option_set: &GpuTypeOptionSet) -> anyhow::Result<String> {
    let name = &option_set.name;
    let underlying_c = rust_to_metal(&option_set.underlying_type)?;

    let lines = format_doc_comments(&option_set.docs, "")
        .chain(once(format!("struct {name} {{")))
        .chain(once(format!("  {underlying_c} raw_value;")))
        .chain(once(format!("  constexpr {name}() thread : raw_value(0) {{}}")))
        .chain(once(format!("  constexpr {name}({underlying_c} __dsl_v) thread : raw_value(__dsl_v) {{}}")))
        .chain(option_set.variants.iter().flat_map(|variant| {
            format_doc_comments(&variant.docs, "  ").chain(once(format!(
                "  static constant constexpr {underlying_c} {} = {};",
                variant.name, variant.value_expression
            )))
        }))
        .chain(once(format!(
            "  constexpr bool contains({underlying_c} flag) const thread {{ return (raw_value & flag) != 0; }}"
        )))
        .chain(once(format!(
            "  constexpr bool contains({underlying_c} flag) const constant {{ return (raw_value & flag) != 0; }}"
        )))
        .chain(once(format!("  constexpr {underlying_c} bits() const thread {{ return raw_value; }}")))
        .chain(once(format!("  constexpr {underlying_c} bits() const constant {{ return raw_value; }}")))
        .chain(once("};".into()))
        .join("\n");

    Ok(lines)
}
