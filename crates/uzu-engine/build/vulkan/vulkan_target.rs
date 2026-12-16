use std::{
    collections::{BTreeMap, HashMap, HashSet},
    fs,
    iter::once,
    path::{Path, PathBuf},
};

use anyhow::Context;
use itertools::Itertools;
use proc_macro2::TokenStream;
use shader_slang::{
    Blob, CompileTarget, CompilerOptions, ComponentType, GlobalSession, Module, ScalarType, TargetDesc,
    reflection::Shader,
};
use spirv::{Capability, Op};
use syn::{BinOp, Expr, Lit, Pat, Stmt, UnOp};
use walkdir::WalkDir;

use crate::{
    common::{codegen::write_tokens, identifiers::KernelName, kernel::Kernel, mangling::static_mangle},
    slang::{
        BlockingSlangCompiler, SlangArgumentType, SlangCompilerFields, SlangGpuTypes, SlangKernel, SlangParameterType,
        SlangTarget, kernel_wrappers, specialization_name,
    },
    vulkan::{
        bindgen,
        slang_entry_point_abi::{SlangEntryPointAbi, SlangEntryPointVariant, specialization_ids},
    },
};

const DEVICE_CAPABILITIES: [Capability; 15] = [
    Capability::Shader,
    Capability::Float16,
    Capability::Int16,
    Capability::Int8,
    Capability::GroupNonUniform,
    Capability::GroupNonUniformArithmetic,
    Capability::GroupNonUniformBallot,
    Capability::GroupNonUniformShuffle,
    Capability::SignedZeroInfNanPreserve,
    Capability::RoundingModeRTE,
    Capability::VulkanMemoryModel,
    Capability::VulkanMemoryModelDeviceScope,
    Capability::PhysicalStorageBufferAddresses,
    Capability::DotProductInput4x8BitPacked,
    Capability::DotProduct,
];
const GATED_CAPABILITIES: [(Capability, &[&str]); 5] = [
    (
        Capability::CooperativeMatrixKHR,
        &[
            "BF16_TENSOR_CORES",
            "FP16_TENSOR_CORES",
            "INT8_TENSOR_CORES_K32",
            "INT8_TENSOR_CORES_K16",
            "QCOM_COOPMAT_INT8",
            "QCOM_COOPMAT_FP",
        ],
    ),
    (Capability::BFloat16TypeKHR, &["BF16_TENSOR_CORES"]),
    (Capability::BFloat16CooperativeMatrixKHR, &["BF16_TENSOR_CORES"]),
    (Capability::CooperativeMatrixPerElementOperationsNV, &["INT8_ELEMENT_FOLD"]),
    (Capability::CooperativeMatrixConversionQCOM, &["QCOM_COOPMAT_INT8", "QCOM_COOPMAT_FP"]),
];

pub const AXIS_FOLD_GROUPS: u32 = 65_535;

#[derive(Clone)]
pub struct VulkanTarget;

impl SlangTarget for VulkanTarget {
    const TARGET_NAME: &'static str = "vulkan";
    const SOURCE_DIRECTORY: &'static str = "src/backends/vulkan/kernel";
    const PRIVATE_GPU_TYPES: Option<&'static str> = Some("vulkan");
    const SESSION_DEFINES: &'static [&'static [(&'static str, &'static str)]] = &[&[], &[("NATIVE_BF16", "1")]];

    fn compiler_options(
        global_session: &GlobalSession,
        options: CompilerOptions,
    ) -> CompilerOptions {
        options
            .emit_spirv_directly(true)
            .vulkan_use_entry_point_name(true)
            .capability(global_session.find_capability("spvGroupNonUniform"))
            .capability(global_session.find_capability("spvGroupNonUniformArithmetic"))
            .capability(global_session.find_capability("spvGroupNonUniformBallot"))
            .capability(global_session.find_capability("spvGroupNonUniformShuffle"))
            .capability(global_session.find_capability("spvCooperativeMatrixKHR"))
            .capability(global_session.find_capability("spvBFloat16KHR"))
            .capability(global_session.find_capability("sm_5_0"))
    }

    fn create_target_desc<'a>(global_session: &'a GlobalSession) -> TargetDesc<'a> {
        TargetDesc::default().format(CompileTarget::Spirv).profile(global_session.find_profile("spirv_1_6"))
    }

    fn specialization_type(slang_type: &str) -> &str {
        match slang_type {
            "bool" => "bool",
            "float" => "float",
            _ => "uint",
        }
    }

    fn axis_guard(axes: &[(String, String)]) -> (String, Vec<String>) {
        if let [(total, size)] = axes {
            let index = format!("__dsl_axis_idx.x + __dsl_axis_idx.y * ({AXIS_FOLD_GROUPS}u * ({size}))");
            let guard = format!("  let __dsl_axis = {index};\n  if (__dsl_axis >= ({total})) return;");
            return (guard, vec!["__dsl_axis".to_owned()]);
        }
        let (guards, indices): (Vec<_>, Vec<_>) = axes
            .iter()
            .zip(["x", "y", "z"])
            .map(|((total, _), axis)| {
                (format!("  if (__dsl_axis_idx.{axis} >= ({total})) return;"), format!("__dsl_axis_idx.{axis}"))
            })
            .unzip();
        (guards.join("\n"), indices)
    }

    fn entry_point_prologue(entry_point: &str) -> String {
        format!(
            "  spirv_asm {{\n    OpCapability RoundingModeRTE;\n    OpCapability SignedZeroInfNanPreserve;\n    \
             OpExtension \"SPV_KHR_float_controls\";\n    \
             OpExecutionMode ${entry_point} RoundingModeRTE 16;\n    \
             OpExecutionMode ${entry_point} RoundingModeRTE 32;\n    \
             OpExecutionMode ${entry_point} SignedZeroInfNanPreserve 16;\n    \
             OpExecutionMode ${entry_point} SignedZeroInfNanPreserve 32;\n  }};"
        )
    }

    fn wrapper(
        fields: &SlangCompilerFields<Self>,
        source_path: &Path,
        module: &Module,
        kernels: &[SlangKernel],
    ) -> anyhow::Result<String> {
        kernels.iter().try_for_each(check_bindable)?;
        let wrappers = kernel_wrappers::<Self>(module, kernels)?;
        let generated = fields.source_directory.join("generated");
        let imports = once("definitions".to_owned())
            .chain(module.dependency_file_paths().filter_map(|path| {
                let path = Path::new(path);
                (path.parent() == Some(&generated))
                    .then(|| Some(format!("generated.{}", path.file_stem()?.to_str()?)))
                    .flatten()
            }))
            .sorted()
            .map(|module| format!("import {module};\n"))
            .chain(once(format!("import {source_path:?};")))
            .collect::<String>();
        Ok(once(imports).chain(wrappers).join("\n\n"))
    }

    fn emit(
        compiler: &BlockingSlangCompiler<Self>,
        gpu_types: &SlangGpuTypes,
        _module: &Module,
        kernels: &[SlangKernel],
        descriptors: &[Kernel],
        linked: &ComponentType,
        output_base: &Path,
    ) -> anyhow::Result<()> {
        let mut declared = BTreeMap::new();
        for kernel in kernels {
            for argument in &kernel.arguments {
                if matches!(argument.argument_type, SlangArgumentType::Specialize { .. }) || argument.pipeline_variants
                {
                    let wire = match Self::specialization_type(&argument.slang_type) {
                        "bool" => ScalarType::Bool,
                        "float" => ScalarType::Float32,
                        _ => ScalarType::Uint32,
                    };
                    declared.insert(specialization_name(&kernel.name, &argument.name), wire);
                }
            }
        }
        let program = linked.layout(0).context("linked Slang program has no layout")?;
        let spec_ids = specialization_ids(program, &declared)?;
        let mut native: Option<ComponentType> = None;

        for (kernel, descriptor) in kernels.iter().zip(descriptors) {
            let new_conditions: Vec<Expr> = kernel
                .preconditions
                .iter()
                .filter(|(phase, _)| phase == "new")
                .map(|(_, condition)| {
                    syn::parse_str(condition)
                        .with_context(|| format!("{}: malformed Precondition '{condition}'", kernel.name))
                })
                .collect::<anyhow::Result<_>>()?;
            let variants = kernel
                .variants()
                .map(|variant| {
                    let types = variant.iter().map(|(_, ty)| ty.to_string()).collect::<Vec<_>>();
                    let variant_values: HashMap<&str, &str> =
                        variant.iter().map(|(name, value)| (&**name, &**value)).collect();
                    let required: HashSet<String> = new_conditions
                        .iter()
                        .flat_map(|condition| required_capabilities(condition, false, &variant_values))
                        .collect();
                    let name = static_mangle(&kernel.name, &types);
                    let (abi, spirv) = entry_point(linked, program, &name)?;
                    let spirv = declared_before_use(spirv()?.as_slice())
                        .with_context(|| format!("{name}: cannot order SPIR-V declarations"))?;
                    check_capabilities(&name, &required, &spirv, false)?;
                    let object_file = output_base.with_file_name(&name).with_extension("spv");
                    write_spirv(&object_file, &spirv)?;

                    let stores_bf16 = types.iter().any(|ty| ty == "bf16")
                        || abi.fields.iter().any(|field| field.layout.as_ref().is_some_and(|l| l.name == "bf16"));
                    let native_file = object_file.with_extension("bf16.spv");
                    let native_bf16 = if stores_bf16 {
                        let native_component = match &native {
                            Some(component) => component,
                            None => {
                                let component = compiler.link(1, &output_base.with_extension("slang"))?;
                                let native_program =
                                    component.layout(0).context("linked native-BF16 program has no layout")?;
                                anyhow::ensure!(
                                    specialization_ids(native_program, &declared)? == spec_ids,
                                    "{}: native-BF16 specialization constants differ",
                                    output_base.display()
                                );
                                native.insert(component)
                            },
                        };
                        let native_program =
                            native_component.layout(0).context("linked native-BF16 program has no layout")?;
                        let (native_abi, native_spirv) = entry_point(native_component, native_program, &name)?;
                        anyhow::ensure!(native_abi == abi, "{name}: native-BF16 ABI differs from portable ABI");
                        let native_spirv = declared_before_use(native_spirv()?.as_slice())
                            .with_context(|| format!("{name}: cannot order SPIR-V declarations"))?;
                        if native_spirv != spirv {
                            check_capabilities(&name, &required, &native_spirv, true)?;
                            write_spirv(&native_file, &native_spirv)?;
                            Some(artifact_path(&native_file)?)
                        } else {
                            if native_file.exists() {
                                fs::remove_file(&native_file)?;
                            }
                            None
                        }
                    } else {
                        if native_file.exists() {
                            fs::remove_file(&native_file)?;
                        }
                        None
                    };
                    Ok(SlangEntryPointVariant {
                        types,
                        abi,
                        spirv: artifact_path(&object_file)?,
                        native_bf16,
                    })
                })
                .collect::<anyhow::Result<Vec<_>>>()?;
            write_tokens(
                bindgen::bindgen(kernel, descriptor, &variants, &spec_ids, &gpu_types.paths, &gpu_types.definitions)?,
                bindgen::binding_file(output_base, &kernel.name),
            )
            .with_context(|| format!("cannot write {} binding", kernel.name))?;
        }
        Ok(())
    }

    fn bindgen_global(
        fields: &SlangCompilerFields<Self>,
        modules: &[(PathBuf, &[Kernel], &[KernelName])],
    ) -> anyhow::Result<TokenStream> {
        let mut spirv = blake3::Hasher::new();
        let output_directory = &fields.output_directory;
        for entry in WalkDir::new(output_directory).sort_by_file_name() {
            let path = entry.with_context(|| format!("cannot walk {}", output_directory.display()))?.into_path();
            if path.extension().is_some_and(|extension| extension == "spv") {
                spirv.update(&fs::read(&path).with_context(|| format!("cannot read {}", path.display()))?);
            }
        }
        println!("cargo::rustc-env=UZU_VULKAN_SPIRV_HASH={}", &spirv.finalize().to_hex()[..16]);
        bindgen::bindgen_umbrella(modules)
    }
}

fn write_spirv(
    path: &Path,
    words: &[u32],
) -> anyhow::Result<()> {
    let bytes = words.iter().flat_map(|word| word.to_le_bytes()).collect::<Vec<_>>();
    fs::write(path, bytes).with_context(|| format!("cannot write {}", path.display()))
}

fn instructions(words: &[u32]) -> anyhow::Result<Vec<&[u32]>> {
    let mut instructions = Vec::new();
    let mut at = 5;
    while at < words.len() {
        let count = (words[at] >> 16) as usize;
        anyhow::ensure!(count > 0 && at + count <= words.len(), "malformed SPIR-V");
        instructions.push(&words[at..at + count]);
        at += count;
    }
    Ok(instructions)
}

fn opcode(instruction: &[u32]) -> Option<Op> {
    Op::from_u32(instruction[0] & 0xffff)
}

// The result id and the ids a type, constant or global variable declaration refers to.
fn declaration(instruction: &[u32]) -> Option<(u32, Vec<u32>)> {
    Some(match opcode(instruction)? {
        Op::TypeVoid | Op::TypeBool | Op::TypeInt | Op::TypeFloat => (instruction[1], Vec::new()),
        Op::TypeVector | Op::TypeMatrix | Op::TypeRuntimeArray => (instruction[1], vec![instruction[2]]),
        Op::TypeArray
        | Op::TypeStruct
        | Op::TypeFunction
        | Op::TypeCooperativeMatrixKHR
        | Op::TypeCooperativeMatrixNV => (instruction[1], instruction[2..].to_vec()),
        Op::TypePointer => (instruction[1], vec![instruction[3]]),
        Op::Undef
        | Op::ConstantTrue
        | Op::ConstantFalse
        | Op::Constant
        | Op::ConstantNull
        | Op::SpecConstantTrue
        | Op::SpecConstantFalse
        | Op::SpecConstant => (instruction[2], vec![instruction[1]]),
        Op::ConstantComposite
        | Op::SpecConstantComposite
        | Op::ConstantCompositeReplicateEXT
        | Op::SpecConstantCompositeReplicateEXT => (instruction[2], [&instruction[1..2], &instruction[3..]].concat()),
        Op::Variable => (instruction[2], [&instruction[1..2], &instruction[4..]].concat()),
        Op::SpecConstantOp => {
            let id_operands = match Op::from_u32(instruction[3]) {
                Some(Op::CompositeExtract) => &instruction[4..5],
                Some(Op::CompositeInsert | Op::VectorShuffle) => &instruction[4..6],
                _ => &instruction[4..],
            };
            (instruction[2], [&instruction[1..2], id_operands].concat())
        },
        _ => return None,
    })
}

// Declares every type before its users, so no pointer needs OpTypeForwardPointer: Slang forward-declares every pointer
// to a struct, and some drivers' compilers crash on a struct whose member pointer is still only forward-declared.
fn declared_before_use(spirv: &[u8]) -> anyhow::Result<Vec<u32>> {
    let (chunks, tail) = spirv.as_chunks::<4>();
    anyhow::ensure!(tail.is_empty() && chunks.len() >= 5, "malformed SPIR-V header");
    let words: Vec<u32> = chunks.iter().map(|word| u32::from_le_bytes(*word)).collect();
    let instructions = instructions(&words)?;
    let is_forward = |inst: &[u32]| opcode(inst) == Some(Op::TypeForwardPointer);
    if !instructions.iter().any(|inst| is_forward(inst)) {
        return Ok(words);
    }
    let start = instructions
        .iter()
        .position(|inst| is_forward(inst) || declaration(inst).is_some())
        .context("SPIR-V declares no types")?;
    let end =
        instructions.iter().position(|inst| opcode(inst) == Some(Op::Function)).context("SPIR-V has no function")?;
    let mut declarations = Vec::new();
    for &inst in instructions[start..end]
        .iter()
        .filter(|inst| !matches!(opcode(inst), Some(Op::TypeForwardPointer | Op::Line | Op::NoLine)))
    {
        let (result, references) =
            declaration(inst).with_context(|| format!("unexpected {:?} among SPIR-V declarations", opcode(inst)))?;
        declarations.push((inst, result, references));
    }
    let positions: HashMap<u32, usize> =
        declarations.iter().enumerate().map(|(pos, (_, result, _))| (*result, pos)).collect();
    let mut emitted = vec![None; declarations.len()];
    let mut ordered = Vec::with_capacity(words.len());
    ordered.extend_from_slice(&words[..5]);
    instructions[..start].iter().for_each(|inst| ordered.extend_from_slice(inst));
    for position in 0..declarations.len() {
        emit_declaration(position, &declarations, &positions, &mut emitted, &mut ordered)?;
    }
    instructions[end..].iter().for_each(|inst| ordered.extend_from_slice(inst));
    Ok(ordered)
}

// `emitted` is None before a declaration is visited, Some(false) while its dependencies are, Some(true) after.
fn emit_declaration(
    position: usize,
    declarations: &[(&[u32], u32, Vec<u32>)],
    positions: &HashMap<u32, usize>,
    emitted: &mut [Option<bool>],
    ordered: &mut Vec<u32>,
) -> anyhow::Result<()> {
    match emitted[position] {
        Some(true) => return Ok(()),
        Some(false) => anyhow::bail!("SPIR-V type {} is recursive", declarations[position].1),
        None => emitted[position] = Some(false),
    }
    for reference in &declarations[position].2 {
        if let Some(&dependency) = positions.get(reference) {
            emit_declaration(dependency, declarations, positions, emitted, ordered)?;
        }
    }
    emitted[position] = Some(true);
    ordered.extend_from_slice(declarations[position].0);
    Ok(())
}

fn check_capabilities(
    entry_point: &str,
    required: &HashSet<String>,
    spirv: &[u32],
    native_bf16: bool,
) -> anyhow::Result<()> {
    for instruction in instructions(spirv)? {
        if opcode(instruction) == Some(Op::Capability) {
            let Some(capability) = Capability::from_u32(instruction[1]) else {
                anyhow::bail!("{entry_point}: unknown SPIR-V capability {}", instruction[1]);
            };
            let gated = GATED_CAPABILITIES.iter().find(|(value, _)| *value == capability);
            let allowed = DEVICE_CAPABILITIES.contains(&capability)
                || (native_bf16 && capability == Capability::BFloat16TypeKHR)
                || gated.is_some_and(|(_, gates)| gates.iter().any(|gate| required.contains(*gate)));
            anyhow::ensure!(
                allowed,
                "{entry_point}: SPIR-V capability {capability:?} is neither enabled on every device nor gated by a precondition"
            );
        }
    }
    Ok(())
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum VariantValue {
    Bool(bool),
    Uint(u32),
}

fn eval_variant_value(
    expr: &Expr,
    variants: &HashMap<&str, &str>,
) -> Option<VariantValue> {
    match expr {
        Expr::Paren(paren) => eval_variant_value(&paren.expr, variants),
        Expr::Lit(lit) => match &lit.lit {
            Lit::Bool(value) => Some(VariantValue::Bool(value.value)),
            Lit::Int(value) => value.base10_parse::<u32>().ok().map(VariantValue::Uint),
            _ => None,
        },
        Expr::Path(path) => {
            let raw = path.path.get_ident().and_then(|ident| variants.get(ident.to_string().as_str()))?;
            match *raw {
                "true" => Some(VariantValue::Bool(true)),
                "false" => Some(VariantValue::Bool(false)),
                other => other.parse::<u32>().ok().map(VariantValue::Uint),
            }
        },
        Expr::Unary(unary) if matches!(unary.op, UnOp::Not(_)) => match eval_variant_value(&unary.expr, variants)? {
            VariantValue::Bool(value) => Some(VariantValue::Bool(!value)),
            VariantValue::Uint(_) => None,
        },
        Expr::Binary(binary) => match (&binary.op, eval_variant_value(&binary.left, variants)) {
            (BinOp::And(_), Some(VariantValue::Bool(false))) => Some(VariantValue::Bool(false)),
            (BinOp::Or(_), Some(VariantValue::Bool(true))) => Some(VariantValue::Bool(true)),
            (BinOp::And(_), Some(VariantValue::Bool(true))) | (BinOp::Or(_), Some(VariantValue::Bool(false))) => {
                eval_variant_value(&binary.right, variants)
            },
            (BinOp::Eq(_), Some(left)) => {
                Some(VariantValue::Bool(left == eval_variant_value(&binary.right, variants)?))
            },
            (BinOp::Ne(_), Some(left)) => {
                Some(VariantValue::Bool(left != eval_variant_value(&binary.right, variants)?))
            },
            _ => None,
        },
        _ => None,
    }
}

fn pat_matches(
    pat: &Pat,
    target: VariantValue,
) -> bool {
    match pat {
        Pat::Wild(_) => true,
        Pat::Paren(paren) => pat_matches(&paren.pat, target),
        Pat::Or(or) => or.cases.iter().any(|case| pat_matches(case, target)),
        Pat::Lit(lit) => match (&lit.lit, target) {
            (Lit::Bool(value), VariantValue::Bool(target)) => value.value == target,
            (Lit::Int(value), VariantValue::Uint(target)) => value.base10_parse::<u32>().ok() == Some(target),
            _ => false,
        },
        _ => false,
    }
}

fn required_capabilities(
    condition: &Expr,
    flags: bool,
    variants: &HashMap<&str, &str>,
) -> Vec<String> {
    match condition {
        Expr::Binary(binary) if matches!((&binary.op, flags), (BinOp::And(_), false) | (BinOp::BitOr(_), true)) => {
            [&binary.left, &binary.right]
                .into_iter()
                .flat_map(|term| required_capabilities(term, flags, variants))
                .collect()
        },
        Expr::Paren(paren) => required_capabilities(&paren.expr, flags, variants),
        Expr::Block(block) if block.block.stmts.len() == 1 => match &block.block.stmts[0] {
            Stmt::Expr(expr, None) => required_capabilities(expr, flags, variants),
            _ => Vec::new(),
        },
        Expr::If(if_expr) => match eval_variant_value(&if_expr.cond, variants) {
            Some(VariantValue::Bool(true)) => match if_expr.then_branch.stmts.last() {
                Some(Stmt::Expr(expr, None)) => required_capabilities(expr, flags, variants),
                _ => Vec::new(),
            },
            Some(VariantValue::Bool(false)) => if_expr
                .else_branch
                .as_ref()
                .map_or_else(Vec::new, |(_, branch)| required_capabilities(branch, flags, variants)),
            _ => Vec::new(),
        },
        Expr::Match(match_expr) => match eval_variant_value(&match_expr.expr, variants) {
            Some(target) => match_expr
                .arms
                .iter()
                .find(|arm| pat_matches(&arm.pat, target))
                .map_or_else(Vec::new, |arm| required_capabilities(&arm.body, flags, variants)),
            None => Vec::new(),
        },
        Expr::MethodCall(call) if !flags && call.method == "contains" => {
            call.args.iter().flat_map(|flag| required_capabilities(flag, true, variants)).collect()
        },
        Expr::Path(path) if flags && bindgen::device_capability(&path.path) => {
            vec![path.path.segments[1].ident.to_string()]
        },
        _ => Vec::new(),
    }
}

fn entry_point<'a>(
    compiled: &'a ComponentType,
    program: &Shader,
    name: &str,
) -> anyhow::Result<(SlangEntryPointAbi, impl FnOnce() -> anyhow::Result<Blob> + 'a)> {
    let (index, entry_point) = program
        .entry_points()
        .enumerate()
        .find(|(_, entry)| entry.name() == Some(name))
        .context("entry point not linked")?;
    let spirv = move || compiled.entry_point_code(index as i64, 0).context("cannot emit entry point SPIR-V");
    Ok((SlangEntryPointAbi::from_reflection(entry_point)?, spirv))
}

fn artifact_path(file: &Path) -> anyhow::Result<String> {
    Ok(file.to_str().context("Slang artifact path is not UTF-8")?.to_owned())
}

fn check_bindable(kernel: &SlangKernel) -> anyhow::Result<()> {
    if let Some(parameter) =
        kernel.parameters.iter().find(|parameter| matches!(parameter.ty, SlangParameterType::GroupShared { .. }))
    {
        anyhow::bail!("kernel '{}': GroupShared {} has no Vulkan binding", kernel.name, parameter.name);
    }
    let has =
        |kind: fn(&SlangArgumentType) -> bool| kernel.arguments.iter().any(|argument| kind(&argument.argument_type));
    anyhow::ensure!(
        !has(|kind| matches!(kind, SlangArgumentType::ThreadContext)),
        "kernel '{}': ThreadContext has no Vulkan binding",
        kernel.name
    );
    let variants = kernel.arguments.iter().filter(|argument| argument.pipeline_variants).count();
    anyhow::ensure!(
        variants <= 1,
        "kernel '{}' marks {variants} arguments PipelineVariants; at most one may be",
        kernel.name
    );
    let axis = has(|kind| matches!(kind, SlangArgumentType::Axis { .. }));
    let groups = has(|kind| matches!(kind, SlangArgumentType::Groups { .. }));
    let threads = has(|kind| matches!(kind, SlangArgumentType::Threads { .. }));
    anyhow::ensure!(
        groups == threads && (axis || groups),
        "kernel '{}' needs either Axis or both Groups and Threads",
        kernel.name
    );
    Ok(())
}
