use anyhow::{Context, anyhow, bail};
use quote::ToTokens;
use syn::{
    Attribute, Expr, ExprLit, Fields, GenericArgument, GenericParam, ItemStruct, Lit, PathArguments, Type, TypeArray,
    TypeParamBound, TypePath,
};

use crate::common::{gpu_types::ensure_repr_c, kernel::KernelBufferAccess};

#[derive(Debug, Clone, Copy)]
pub enum GpuTypeStructParam {
    Lifetime,
    Backend,
    Buffer,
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

fn parse_buffer_reference_shape(ty: &Type) -> anyhow::Result<(KernelBufferAccess, bool)> {
    let (ty, optional) = if let Type::Path(path) = ty
        && let Some(segment) = path.path.segments.last()
        && segment.ident == "Option"
    {
        let PathArguments::AngleBracketed(args) = &segment.arguments else {
            bail!("Expected Option<&T> or Option<&mut T> on buffer field");
        };
        let Some(GenericArgument::Type(inner)) = args.args.first() else {
            bail!("Expected a reference type inside Option on buffer field");
        };
        (inner, true)
    } else {
        (ty, false)
    };
    let Type::Reference(reference) = ty else {
        bail!("Expected a buffer reference, found {}", ty.to_token_stream());
    };
    let access = if reference.mutability.is_some() {
        KernelBufferAccess::ReadWrite
    } else {
        KernelBufferAccess::Read
    };
    Ok((access, optional))
}

impl GpuTypeStructFieldType {
    fn parse(
        ty: Type,
        attrs: &[Attribute],
    ) -> anyhow::Result<Self> {
        if let Some((element, coherent, atomic)) = parse_buffer_field_attr(attrs)? {
            let (access, optional) = parse_buffer_reference_shape(&ty)?;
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
}

#[derive(Debug, Clone)]
pub struct GpuTypeStruct {
    pub name: Box<str>,
    pub fields: Box<[GpuTypeStructField]>,
    pub params: Box<[GpuTypeStructParam]>,
}

impl GpuTypeStruct {
    pub fn has_buffers(&self) -> bool {
        self.fields.iter().any(|field| matches!(field.ty, GpuTypeStructFieldType::Buffer { .. }))
    }

    pub fn parse(item: ItemStruct) -> anyhow::Result<Self> {
        let name = item.ident.to_string().into();
        let params = item.generics.params.iter().filter_map(|param| match param {
            GenericParam::Lifetime(_) => Some(GpuTypeStructParam::Lifetime),
            GenericParam::Type(ty) => {
                let is_backend = ty.bounds.iter().any(|bound| {
                    matches!(bound, TypeParamBound::Trait(t) if t.path.segments.last().is_some_and(|s| s.ident == "Backend"))
                });
                Some(if is_backend { GpuTypeStructParam::Backend } else { GpuTypeStructParam::Buffer })
            },
            GenericParam::Const(_) => None,
        }).collect();

        let Fields::Named(item_fields) = item.fields else {
            bail!("Only structs with named fields are supported, found: {:?}", item.fields);
        };

        let fields = item_fields
            .named
            .into_iter()
            .map(|field| {
                Ok(GpuTypeStructField {
                    name: field.ident.context("Field doesn't have ident")?.to_string().into(),
                    ty: GpuTypeStructFieldType::parse(field.ty, &field.attrs).context("Cannot parse field type")?,
                })
            })
            .collect::<anyhow::Result<Box<[GpuTypeStructField]>>>()?;

        let parsed = Self {
            name,
            fields,
            params,
        };
        if !parsed.has_buffers() {
            ensure_repr_c(&item.attrs)?;
        }
        Ok(parsed)
    }
}
