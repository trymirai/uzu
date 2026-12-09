use std::collections::HashMap;

use anyhow::{Context, anyhow, bail};
use quote::ToTokens;
use syn::{
    Attribute, Expr, ExprLit, Fields, GenericArgument, GenericParam, Generics, ItemStruct, Lit, PathArguments, Type,
    TypeArray, TypeParam, TypeParamBound, TypePath, WherePredicate,
};

use crate::common::{
    gpu_types::{ensure_repr_c, parse_doc_comments},
    kernel::KernelBufferAccess,
};

#[derive(Debug, Clone, Copy)]
pub enum GpuTypeStructParam {
    Lifetime,
    Backend,
    Buffer,
    BufferView(KernelBufferAccess),
}

impl GpuTypeStructParam {
    fn from_type(
        param: &TypeParam,
        generics: &Generics,
    ) -> Self {
        let where_bounds = generics.where_clause.iter().flat_map(|clause| &clause.predicates).filter_map(|predicate| {
            let WherePredicate::Type(predicate) = predicate else {
                return None;
            };
            let Type::Path(path) = &predicate.bounded_ty else {
                return None;
            };
            path.path.is_ident(&param.ident).then_some(&predicate.bounds)
        });
        for bound in param.bounds.iter().chain(where_bounds.flatten()) {
            if let TypeParamBound::Trait(bound) = bound
                && let Some(segment) = bound.path.segments.last()
            {
                match segment.ident.to_string().as_str() {
                    "Backend" => return Self::Backend,
                    "BufferRef" => return Self::BufferView(KernelBufferAccess::Read),
                    "BufferMut" => return Self::BufferView(KernelBufferAccess::ReadWrite),
                    _ => {},
                }
            }
        }
        Self::Buffer
    }
}

#[derive(Debug, Clone)]
pub enum GpuTypeStructFieldType {
    Scalar(Box<str>),
    Array {
        element: Box<str>,
        length: usize,
    },
    Buffer {
        element: Box<str>,
        access: KernelBufferAccess,
        coherent: bool,
        atomic: bool,
        optional: bool,
    },
}

fn parse_buffer_field_attr(attrs: &[Attribute]) -> anyhow::Result<Option<(Box<str>, bool, bool)>> {
    let Some(attr) = attrs.iter().find(|attr| attr.path().is_ident("buffer")) else {
        return Ok(None);
    };
    let mut element: Option<Box<str>> = None;
    let mut coherent = false;
    let mut atomic = false;

    attr.parse_nested_meta(|meta| {
        if meta.path.is_ident("type") {
            if element.is_some() {
                return Err(meta.error("Duplicate buffer element type"));
            }
            let ty: Type = meta.value()?.parse()?;
            element = Some(ty.into_token_stream().to_string().into());
        } else if meta.path.is_ident("coherent") {
            coherent = true;
        } else if meta.path.is_ident("atomic") {
            atomic = true;
        } else {
            return Err(meta.error("Expected `type = T`, `coherent`, or `atomic`"));
        }
        Ok(())
    })
    .context("Invalid #[buffer(...)] attribute")?;

    let element = element.context("#[buffer(...)] requires `type = T`")?;
    Ok(Some((element, coherent, atomic)))
}

fn parse_buffer_access(
    ty: &Type,
    views: &HashMap<syn::Ident, KernelBufferAccess>,
) -> anyhow::Result<(KernelBufferAccess, bool)> {
    let (ty, optional) = if let Type::Path(path) = ty
        && let Some(segment) = path.path.segments.last()
        && segment.ident == "Option"
    {
        let PathArguments::AngleBracketed(args) = &segment.arguments else {
            bail!("Expected a buffer type inside Option");
        };
        let Some(GenericArgument::Type(inner)) = args.args.first() else {
            bail!("Expected a buffer type inside Option");
        };
        (inner, true)
    } else {
        (ty, false)
    };
    let access = match ty {
        Type::Reference(reference) if reference.mutability.is_some() => KernelBufferAccess::ReadWrite,
        Type::Reference(_) => KernelBufferAccess::Read,
        Type::Path(path) if let Some(access) = path.path.get_ident().and_then(|name| views.get(name)) => *access,
        _ => {
            bail!("Expected a buffer reference or a BufferRef/BufferMut type parameter, found {}", ty.to_token_stream())
        },
    };
    Ok((access, optional))
}

impl GpuTypeStructFieldType {
    fn parse(
        ty: Type,
        attrs: &[Attribute],
        views: &HashMap<syn::Ident, KernelBufferAccess>,
    ) -> anyhow::Result<Self> {
        if let Some((element, coherent, atomic)) = parse_buffer_field_attr(attrs)? {
            let (access, optional) = parse_buffer_access(&ty, views)?;
            return Ok(Self::Buffer {
                element,
                access,
                coherent,
                atomic,
                optional,
            });
        }

        match ty {
            Type::Path(TypePath {
                qself: _,
                path,
                attrs: _,
            }) => Ok(Self::Scalar(path.into_token_stream().to_string().into())),
            Type::Array(TypeArray {
                bracket_token: _,
                elem,
                semi_token: _,
                len,
                attrs: _,
            }) => {
                let Type::Path(elem) = *elem else {
                    bail!("Array element must be a Path, found {elem:?}");
                };

                let Expr::Lit(ExprLit {
                    attrs: _,
                    lit: Lit::Int(len),
                }) = len
                else {
                    bail!("Array length must be an integer literal, found: {len:?}");
                };

                Ok(Self::Array {
                    element: elem.into_token_stream().to_string().into(),
                    length: len.base10_parse().context("Cannot parse array length")?,
                })
            },
            ty => Err(anyhow!("Expected Array or Path, found {ty:?}")),
        }
    }
}

#[derive(Debug, Clone)]
pub struct GpuTypeStructField {
    pub name: Box<str>,
    pub ty: GpuTypeStructFieldType,
    pub docs: Box<[Box<str>]>,
}

#[derive(Debug, Clone)]
pub struct GpuTypeStruct {
    pub name: Box<str>,
    pub fields: Box<[GpuTypeStructField]>,
    pub params: Box<[GpuTypeStructParam]>,
    pub docs: Box<[Box<str>]>,
}

impl GpuTypeStruct {
    pub fn has_buffers(&self) -> bool {
        self.fields.iter().any(|field| matches!(field.ty, GpuTypeStructFieldType::Buffer { .. }))
    }

    pub fn parse(item: ItemStruct) -> anyhow::Result<Self> {
        let name = item.ident.to_string().into();
        let mut views = HashMap::new();
        let mut params = Vec::new();
        for param in &item.generics.params {
            match param {
                GenericParam::Lifetime(_) => params.push(GpuTypeStructParam::Lifetime),
                GenericParam::Type(ty) => {
                    let kind = GpuTypeStructParam::from_type(ty, &item.generics);
                    if let GpuTypeStructParam::BufferView(access) = kind {
                        views.insert(ty.ident.clone(), access);
                    }
                    params.push(kind);
                },
                GenericParam::Const(_) => {},
            }
        }

        let Fields::Named(item_fields) = item.fields else {
            bail!("Only structs with named fields are supported, found: {:?}", item.fields);
        };

        let fields = item_fields
            .named
            .into_iter()
            .map(|field| {
                Ok(GpuTypeStructField {
                    name: field.ident.context("Field doesn't have ident")?.to_string().into(),
                    docs: parse_doc_comments(&field.attrs),
                    ty: GpuTypeStructFieldType::parse(field.ty, &field.attrs, &views)
                        .context("Cannot parse field type")?,
                })
            })
            .collect::<anyhow::Result<Box<[GpuTypeStructField]>>>()?;

        let parsed = Self {
            name,
            fields,
            params: params.into_boxed_slice(),
            docs: parse_doc_comments(&item.attrs),
        };
        if !parsed.has_buffers() {
            ensure_repr_c(&item.attrs)?;
        }
        Ok(parsed)
    }
}
