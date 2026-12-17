use std::{
    collections::{BTreeSet, HashMap},
    fmt::Write as _,
    path::Path,
};

use anyhow::{Context, bail};

use crate::metal::{
    intrinsics::{AIR_MODULE_FOOTER, LL_HEADER},
    toolchain::MetalToolchain,
};

const POLICIES: &[(&str, u16)] = &[("Cached", 0), ("BypassL1", 1), ("BypassL1L2", 3)];

const SCALARS: &[(&str, usize)] = &[
    ("char", 1),
    ("int8_t", 1),
    ("uchar", 1),
    ("short", 2),
    ("ushort", 2),
    ("int", 4),
    ("uint", 4),
    ("long", 8),
    ("ulong", 8),
    ("half", 2),
    ("bfloat", 2),
    ("float", 4),
];
const WIDTHS: &[usize] = &[1, 2, 3, 4, 8, 16];

struct IrVector {
    is_vec: bool,
    vector_ty: String,
    val_code: String,
    ptr_code: String,
}

fn parse_ir_vector(typ: &str) -> anyhow::Result<IrVector> {
    let is_vec = typ.starts_with('<');
    let vector_ty = if is_vec {
        typ.to_owned()
    } else {
        format!("<1 x {typ}>")
    };
    let (width, element) = vector_ty
        .strip_prefix('<')
        .and_then(|s| s.strip_suffix('>'))
        .and_then(|s| s.split_once(" x "))
        .with_context(|| format!("malformed LLVM vector type: {vector_ty}"))?;
    let elem_code = match element {
        "half" => "f16",
        "bfloat" => "bf16",
        "float" => "f32",
        other => other,
    };
    let val_code = format!("v{width}{elem_code}");
    let ptr_code = if is_vec {
        val_code.clone()
    } else {
        elem_code.to_owned()
    };
    Ok(IrVector {
        is_vec,
        vector_ty,
        val_code,
        ptr_code,
    })
}

fn parse_declare(line: &str) -> anyhow::Result<(&str, &str)> {
    let after_at = line.split('@').nth(1).with_context(|| format!("missing '@' in declare: {line}"))?;
    let (name, rest) = after_at.split_once('(').with_context(|| format!("missing '(' in declare: {line}"))?;
    let (ptr_part, _) =
        rest.split_once(" addrspace(1)*").with_context(|| format!("missing addrspace(1)* in declare: {line}"))?;
    Ok((name, ptr_part.trim()))
}

pub fn generate_ll(
    toolchain: &MetalToolchain,
    common_dir: &Path,
) -> anyhow::Result<String> {
    let mut probe = String::from("#include \"cache_control.h\"\nusing namespace metal;\n");
    let mut probe_policies: Vec<u16> = Vec::new();
    for &(scalar, size) in SCALARS {
        for &width in WIDTHS {
            if size * width > 16 {
                continue;
            }
            let typ = format!("T_{scalar}_{width}");
            if width > 1 {
                let _ = writeln!(probe, "using {typ} = {scalar} __attribute__((ext_vector_type({width})));");
            } else {
                let _ = writeln!(probe, "using {typ} = {scalar};");
            }
            for &(pol_name, pol_val) in POLICIES {
                let idx = probe_policies.len();
                probe_policies.push(pol_val);
                let _ = writeln!(
                    probe,
                    "kernel void cc_probe_{idx}(const device {typ}* p [[buffer(0)]], device {typ}* out [[buffer(1)]]) {{\n  store_cache_control<CachePolicy::{pol_name}>(out, load_cache_control<CachePolicy::{pol_name}>(p));\n}}"
                );
            }
        }
    }

    let compiled = toolchain.emit_probe_ir(common_dir, &probe)?;

    let mut sym_types: HashMap<&str, &str> = HashMap::new();
    let mut sym_policy: HashMap<&str, (bool, u16)> = HashMap::new();
    let mut current_idx: Option<usize> = None;

    for line in compiled.lines() {
        if line.starts_with("declare ")
            && (line.contains("load_cache_control_agx3") || line.contains("store_cache_control_agx3"))
        {
            let (name, typ) = parse_declare(line)?;
            sym_types.insert(name, typ);
        } else if line.starts_with("define ")
            && let Some(idx) =
                line.split("@cc_probe_").nth(1).and_then(|s| s.split('(').next()).and_then(|s| s.parse().ok())
        {
            current_idx = Some(idx);
        } else if line == "}" {
            current_idx = None;
        } else if let Some(idx) = current_idx
            && let Some(sym) = line.split_once('@').and_then(|(_, rest)| rest.split_once('(')).map(|(s, _)| s)
        {
            if sym.contains("load_cache_control_agx3") {
                sym_policy.insert(sym, (true, probe_policies[idx]));
            } else if sym.contains("store_cache_control_agx3") {
                sym_policy.insert(sym, (false, probe_policies[idx]));
            }
        }
    }

    let expected = probe_policies.len() * 2;
    if sym_policy.len() != expected {
        bail!("expected {expected} cache_control agx3 specializations, found {}", sym_policy.len());
    }

    let mut ir = String::from(LL_HEADER);
    let mut declarations = BTreeSet::new();

    for (name, (is_load, policy)) in sym_policy.into_iter().collect::<BTreeSet<_>>() {
        let typ = *sym_types.get(name).with_context(|| format!("missing declare for {name}"))?;
        let v = parse_ir_vector(typ)?;

        if is_load {
            let intrinsic = format!("llvm.agx3.load.with.cachectl.global.{}.p1{}", v.val_code, v.ptr_code);
            let _ = writeln!(ir, "define {typ} @{name}({typ} addrspace(1)* %p) alwaysinline nounwind readonly {{");
            let _ = writeln!(ir, "  %v = call {} @{intrinsic}({typ} addrspace(1)* %p, i16 {policy})", v.vector_ty);
            if v.is_vec {
                let _ = writeln!(ir, "  ret {typ} %v\n}}\n");
            } else {
                let _ = writeln!(ir, "  %s = extractelement {} %v, i32 0", v.vector_ty);
                let _ = writeln!(ir, "  ret {typ} %s\n}}\n");
            }
            declarations
                .insert(format!("declare {} @{intrinsic}({typ} addrspace(1)*, i16) nounwind readonly", v.vector_ty));
        } else {
            let intrinsic = format!("llvm.agx3.store.with.cachectl.global.p1{}.{}", v.ptr_code, v.val_code);
            let _ = writeln!(ir, "define void @{name}({typ} addrspace(1)* %p, {typ} %val) alwaysinline nounwind {{");
            if v.is_vec {
                let _ = writeln!(ir, "  call void @{intrinsic}({typ} addrspace(1)* %p, {typ} %val, i16 {policy})");
            } else {
                let _ = writeln!(ir, "  %v = insertelement {} undef, {typ} %val, i32 0", v.vector_ty);
                let _ =
                    writeln!(ir, "  call void @{intrinsic}({typ} addrspace(1)* %p, {} %v, i16 {policy})", v.vector_ty);
            }
            ir.push_str("  ret void\n}\n\n");
            declarations
                .insert(format!("declare void @{intrinsic}({typ} addrspace(1)*, {}, i16) nounwind", v.vector_ty));
        }
    }

    for decl in declarations {
        let _ = writeln!(ir, "{decl}");
    }
    ir.push_str(AIR_MODULE_FOOTER);
    Ok(ir)
}
