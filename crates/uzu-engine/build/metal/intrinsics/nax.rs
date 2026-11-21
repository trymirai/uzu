use std::{
    collections::{BTreeSet, HashMap},
    fmt::Write as _,
    path::Path,
};

use anyhow::bail;
use itertools::iproduct;

use crate::metal::{
    intrinsics::{AIR_MODULE_FOOTER, LL_HEADER},
    toolchain::MetalToolchain,
};

struct NaxVariant {
    call: String,
    a_metal: &'static str,
    b_metal: &'static str,
    c_metal: &'static str,
    d_metal: &'static str,
    a_ir: String,
    b_ir: String,
    c_ir: &'static str,
    d_ir: &'static str,
    a_intr_ir: String,
    b_intr_ir: String,
    intrinsic: String,
    a_flag: u32,
    b_flag: u32,
}

struct IgemmShape {
    name: &'static str,
    a_metal: &'static str,
    b_metal: &'static str,
    c_metal: &'static str,
    fp_metal: &'static str,
    a_ir: &'static str,
    b_ir: &'static str,
    c_ir: &'static str,
    fp_ir: &'static str,
    a_intr_ir: &'static str,
    b_intr_ir: &'static str,
}

fn variants() -> Vec<NaxVariant> {
    let mut list = Vec::new();
    const BOOLS: [bool; 2] = [false, true];

    const IGEMM_SHAPES: &[IgemmShape] = &[
        IgemmShape {
            name: "igemm16x16x16",
            a_metal: "metal::uint2",
            b_metal: "metal::uint2",
            c_metal: "I32x8",
            fp_metal: "F32x8",
            a_ir: "<2 x i32>",
            b_ir: "<2 x i32>",
            c_ir: "<8 x i32>",
            fp_ir: "<8 x float>",
            a_intr_ir: "i64",
            b_intr_ir: "i64",
        },
        IgemmShape {
            name: "igemm8x16x16",
            a_metal: "uint",
            b_metal: "metal::uint2",
            c_metal: "I32x4",
            fp_metal: "F32x4",
            a_ir: "i32",
            b_ir: "<2 x i32>",
            c_ir: "<4 x i32>",
            fp_ir: "<4 x float>",
            a_intr_ir: "i32",
            b_intr_ir: "i64",
        },
        IgemmShape {
            name: "igemm16x8x16",
            a_metal: "metal::uint2",
            b_metal: "uint",
            c_metal: "I32x4",
            fp_metal: "F32x4",
            a_ir: "<2 x i32>",
            b_ir: "i32",
            c_ir: "<4 x i32>",
            fp_ir: "<4 x float>",
            a_intr_ir: "i64",
            b_intr_ir: "i32",
        },
    ];

    for (sh, sa, sb, ta, tb, sat, fp) in iproduct!(IGEMM_SHAPES, BOOLS, BOOLS, BOOLS, BOOLS, BOOLS, BOOLS) {
        let suffix = match (sat, fp) {
            (false, false) => "",
            (true, false) => ".sat",
            (false, true) => ".fp",
            (true, true) => ".sat.fp",
        };
        let fn_name = if fp {
            format!("{}_fp", sh.name)
        } else {
            sh.name.to_owned()
        };
        list.push(NaxVariant {
            call: format!("{fn_name}<{sa}, {sb}, {ta}, {tb}, {sat}>"),
            a_metal: sh.a_metal,
            b_metal: sh.b_metal,
            c_metal: sh.c_metal,
            d_metal: if fp {
                sh.fp_metal
            } else {
                sh.c_metal
            },
            a_ir: sh.a_ir.to_owned(),
            b_ir: sh.b_ir.to_owned(),
            c_ir: sh.c_ir,
            d_ir: if fp {
                sh.fp_ir
            } else {
                sh.c_ir
            },
            a_intr_ir: sh.a_intr_ir.to_owned(),
            b_intr_ir: sh.b_intr_ir.to_owned(),
            intrinsic: format!("llvm.agx3.{}{suffix}", sh.name),
            a_flag: 2 * u32::from(sa) + u32::from(ta),
            b_flag: 2 * u32::from(sb) + u32::from(tb),
        });
    }

    const FLOAT_TYPES: &[(&str, &str, &str, &str)] = &[
        ("f16", "half", "F16x8", "F16x4"),
        ("bf16", "bfloat", "BF16x8", "BF16x4"),
        ("f32", "float", "F32x8", "F32x4"),
    ];
    for (&(an, at, a8, a4), &(bn, bt, b8, b4), ta, tb) in iproduct!(FLOAT_TYPES, FLOAT_TYPES, BOOLS, BOOLS) {
        for (shape, a_metal, b_metal, c_metal, a_n, b_n, c_ir) in [
            ("fgemm16x16x16", a8, b8, "F32x8", 8u32, 8u32, "<8 x float>"),
            ("fgemm8x16x16", a4, b8, "F32x4", 4u32, 8u32, "<4 x float>"),
            ("fgemm16x8x16", a8, b4, "F32x4", 8u32, 4u32, "<4 x float>"),
        ] {
            let a_ir = format!("<{a_n} x {at}>");
            let b_ir = format!("<{b_n} x {bt}>");
            list.push(NaxVariant {
                call: format!("{shape}<{ta}, {tb}>"),
                a_metal,
                b_metal,
                c_metal,
                d_metal: c_metal,
                a_intr_ir: a_ir.clone(),
                b_intr_ir: b_ir.clone(),
                a_ir,
                b_ir,
                c_ir,
                d_ir: c_ir,
                intrinsic: format!("llvm.agx3.{shape}.v{a_n}{an}.v{b_n}{bn}"),
                a_flag: u32::from(ta),
                b_flag: u32::from(tb),
            });
        }
    }
    list
}

pub fn generate_ll(
    toolchain: &MetalToolchain,
    common_dir: &Path,
) -> anyhow::Result<String> {
    let variants = variants();

    let mut probe = String::from("#include \"nax.h\"\n");
    for (i, v) in variants.iter().enumerate() {
        let _ = writeln!(
            probe,
            "kernel void nax_probe_{i}(const device {}* a [[buffer(0)]], const device {}* b [[buffer(1)]], const device {}* c [[buffer(2)]], device {}* d [[buffer(3)]]) {{\n  d[0] = {}(a[0], b[0], c[0]);\n}}",
            v.a_metal, v.b_metal, v.c_metal, v.d_metal, v.call
        );
    }

    let compiled = toolchain.emit_probe_ir(common_dir, &probe)?;

    let mut names: HashMap<usize, String> = HashMap::new();
    let mut current_idx: Option<usize> = None;
    for line in compiled.lines() {
        if line.starts_with("define ")
            && let Some(idx) =
                line.split("@nax_probe_").nth(1).and_then(|s| s.split('(').next()).and_then(|s| s.parse().ok())
        {
            current_idx = Some(idx);
        } else if line == "}" {
            current_idx = None;
        } else if let Some(idx) = current_idx
            && let Some(sym) = line.split_once('@').and_then(|(_, rest)| rest.split_once('(')).map(|(s, _)| s)
            && (sym.contains("igemm") || sym.contains("fgemm"))
        {
            names.insert(idx, sym.to_owned());
        }
    }

    if names.len() != variants.len() || names.values().collect::<BTreeSet<_>>().len() != variants.len() {
        bail!("nax symbol probe found {} unique of {} specializations", names.len(), variants.len());
    }

    let mut ir = String::from(LL_HEADER);
    let mut declarations = BTreeSet::new();

    for (i, v) in variants.iter().enumerate() {
        let sym = &names[&i];
        let _ = writeln!(
            ir,
            "define {} @{}({} %a, {} %b, {} %c) alwaysinline convergent nounwind {{",
            v.d_ir, sym, v.a_ir, v.b_ir, v.c_ir
        );
        let av = if v.a_ir != v.a_intr_ir {
            let _ = writeln!(ir, "  %aa = bitcast {} %a to {}", v.a_ir, v.a_intr_ir);
            "%aa"
        } else {
            "%a"
        };
        let bv = if v.b_ir != v.b_intr_ir {
            let _ = writeln!(ir, "  %bb = bitcast {} %b to {}", v.b_ir, v.b_intr_ir);
            "%bb"
        } else {
            "%b"
        };
        let _ = writeln!(
            ir,
            "  %d = call {} @{}({} {}, i32 {}, {} {}, i32 {}, {} %c)",
            v.c_ir, v.intrinsic, v.a_intr_ir, av, v.a_flag, v.b_intr_ir, bv, v.b_flag, v.c_ir
        );
        if v.d_ir != v.c_ir {
            let _ = writeln!(ir, "  %out = bitcast {} %d to {}", v.c_ir, v.d_ir);
            let _ = writeln!(ir, "  ret {} %out\n}}\n", v.d_ir);
        } else {
            let _ = writeln!(ir, "  ret {} %d\n}}\n", v.d_ir);
        }

        declarations.insert(format!(
            "declare {} @{}({}, i32 immarg, {}, i32 immarg, {}) convergent nounwind",
            v.c_ir, v.intrinsic, v.a_intr_ir, v.b_intr_ir, v.c_ir
        ));
    }

    for decl in declarations {
        let _ = writeln!(ir, "{decl}");
    }
    ir.push_str(AIR_MODULE_FOOTER);
    Ok(ir)
}
