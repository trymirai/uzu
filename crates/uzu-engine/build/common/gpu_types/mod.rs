#![allow(unused)]
use std::{
    borrow::Borrow,
    env, fs,
    path::{Path, PathBuf},
};

use anyhow::Context;
use derive_more::{AsRef, Deref, Display, From};
use syn::{Attribute, Expr, ExprLit, Ident, Item, Lit, Meta};

use crate::common::sources::source_files;

mod item_constant;
mod item_enum;
mod item_option_set;
mod item_struct;

pub use item_constant::GpuTypeConstant;
pub use item_enum::GpuTypeEnum;
pub use item_option_set::{GpuTypeOptionSet, GpuTypeOptionSetVariant};
pub use item_struct::{GpuTypeStruct, GpuTypeStructFieldType, GpuTypeStructParam};

#[derive(Clone, Debug, PartialEq, Eq, Hash, From, AsRef, Deref, Display)]
#[as_ref(str)]
#[deref(forward)]
#[from(forward)]
pub struct GpuTypeName(String);

impl Borrow<str> for GpuTypeName {
    fn borrow(&self) -> &str {
        &self.0
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, From, AsRef, Deref, Display)]
#[as_ref(str)]
#[deref(forward)]
#[from(forward)]
pub struct GpuTypePath(String);

fn ensure_repr_c(attrs: &[Attribute]) -> anyhow::Result<()> {
    anyhow::ensure!(
        attrs.iter().any(|attr| attr.path().is_ident("repr") && attr.parse_args::<Ident>().is_ok_and(|arg| arg == "C")),
        "Does not have repr(c)"
    );

    Ok(())
}

pub fn parse_doc_comments(attrs: &[Attribute]) -> Box<[Box<str>]> {
    attrs
        .iter()
        .filter(|attr| attr.path().is_ident("doc"))
        .filter_map(|attr| match &attr.meta {
            Meta::NameValue(nv) => match &nv.value {
                Expr::Lit(ExprLit {
                    attrs: _,
                    lit: Lit::Str(lit),
                }) => Some(lit.value()),
                _ => None,
            },
            _ => None,
        })
        .flat_map(|doc| {
            if doc.is_empty() {
                vec![Box::<str>::from("")]
            } else {
                doc.lines()
                    .map(|line| line.strip_prefix(' ').unwrap_or(line).trim_end().to_string().into_boxed_str())
                    .collect()
            }
        })
        .collect::<Vec<_>>()
        .into_boxed_slice()
}

pub fn format_doc_comments<'a>(
    docs: &'a [Box<str>],
    indent: &'a str,
) -> impl Iterator<Item = String> + 'a {
    docs.iter().map(move |doc| {
        if doc.is_empty() {
            format!("{indent}//")
        } else {
            format!("{indent}// {doc}")
        }
    })
}

#[derive(Debug)]
pub enum GpuType {
    Constant(GpuTypeConstant),
    Enum(GpuTypeEnum),
    Struct(GpuTypeStruct),
    OptionSet(GpuTypeOptionSet),
}

#[derive(Debug)]
pub struct GpuTypeFile {
    pub name: Box<str>,
    pub docs: Box<[Box<str>]>,
    pub types: Box<[GpuType]>,
}

impl GpuTypeFile {
    fn scan(path: &Path) -> anyhow::Result<Self> {
        let name = path.file_stem().context("No file stem")?.to_string_lossy().into();

        let source = fs::read_to_string(path).context("Cannot read source")?;
        let ast = syn::parse_file(&source).context("Cannot parse ast")?;
        let docs = parse_doc_comments(&ast.attrs);

        let tys = ast
            .items
            .into_iter()
            .filter_map(|item| match item {
                Item::Const(item) => Some(GpuTypeConstant::parse(item).map(GpuType::Constant)),
                Item::Enum(item) => Some(GpuTypeEnum::parse(item).map(GpuType::Enum)),
                Item::Struct(item) => Some(GpuTypeStruct::parse(item).map(GpuType::Struct)),
                Item::Macro(item) if item.mac.path.is_ident("bitflags") => {
                    Some(GpuTypeOptionSet::parse(item.mac.tokens).map(GpuType::OptionSet))
                },
                _ => None,
            })
            .collect::<anyhow::Result<Box<[GpuType]>>>()?;

        Ok(Self {
            name,
            docs,
            types: tys,
        })
    }
}

#[derive(Debug)]
pub struct GpuTypes {
    pub module_path: Box<str>,
    pub files: Box<[GpuTypeFile]>,
}

impl GpuTypes {
    pub fn scan(backend: &str) -> anyhow::Result<Self> {
        let src_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").context("Missing CARGO_MANIFEST_DIR")?)
            .join(format!("src/backends/{backend}/gpu_types"));
        println!("cargo::rerun-if-changed={}", src_dir.display());

        let sources: Vec<PathBuf> =
            source_files(&src_dir, "rs")?.into_iter().filter(|e| e.file_stem() != Some("mod".as_ref())).collect();

        Ok(Self {
            module_path: format!("crate::backends::{backend}::gpu_types").into(),
            files: sources
                .into_iter()
                .map(|source| {
                    GpuTypeFile::scan(&source)
                        .with_context(|| format!("Failed to scan {}", source.as_os_str().to_str().unwrap()))
                })
                .collect::<anyhow::Result<Box<[GpuTypeFile]>>>()?,
        })
    }
}
