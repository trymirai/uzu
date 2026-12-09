use proc_macro2::TokenStream;
use quote::{format_ident, quote};
use syn::{Ident, Token, Variant, punctuated::Punctuated};

use crate::{
    backends::{
        Backend,
        typescript::{is_byte_vector, option_inner, optional_class_field_type},
    },
    contexts::{
        AliasContext, ClassContext, EnumerationContext, EnumerationShape, ErrorContext, ErrorShape,
        ImplementationContext, MethodMetadata, StructureContext,
    },
    types::{ClassFlavor, MethodFlavor, StructureFlavor},
};

pub struct Napi;

impl Backend for Napi {
    fn prepare_structure(
        item: &mut syn::ItemStruct,
        flavor: &StructureFlavor,
    ) {
        if matches!(flavor, StructureFlavor::Class) {
            declare_nullable_fields(item);
        }
    }

    fn structure_attributes(context: &StructureContext) -> TokenStream {
        match context.flavor {
            StructureFlavor::Plain => quote! {
                #[cfg_attr(feature = "bindings-napi", napi_derive::napi(object))]
            },
            StructureFlavor::Class => quote! {
                #[cfg_attr(feature = "bindings-napi", napi_derive::napi(constructor))]
            },
        }
    }

    fn structure_companions(context: &StructureContext) -> TokenStream {
        let type_name = &context.item.ident;
        match context.flavor {
            StructureFlavor::Plain => struct_value_implementations(type_name),
            StructureFlavor::Class => class_value_implementations(type_name),
        }
    }

    fn class_attributes(context: &ClassContext) -> TokenStream {
        match context.flavor {
            ClassFlavor::Plain => quote! {
                #[cfg_attr(feature = "bindings-napi", napi_derive::napi)]
            },
            ClassFlavor::Stream => quote! {
                #[cfg_attr(feature = "bindings-napi", napi_derive::napi(async_iterator))]
            },
        }
    }

    fn enumeration_attributes(context: &EnumerationContext) -> TokenStream {
        match context.shape {
            EnumerationShape::Unit => quote! {
                #[cfg_attr(feature = "bindings-napi", napi_derive::napi(string_enum))]
            },
            EnumerationShape::Data => quote! {},
        }
    }

    fn enumeration_companions(context: &EnumerationContext) -> TokenStream {
        match context.shape {
            EnumerationShape::Unit => quote! {},
            EnumerationShape::Data => enum_variant_classes(&context.item.ident, &context.item.variants),
        }
    }

    fn alias_attributes(_context: &AliasContext) -> TokenStream {
        quote! {
            #[cfg_attr(feature = "bindings-napi", napi_derive::napi)]
        }
    }

    fn implementation_attributes(_context: &ImplementationContext) -> TokenStream {
        quote! {
            #[cfg_attr(feature = "bindings-napi", napi_derive::napi)]
        }
    }

    fn method_attributes(metadata: &MethodMetadata) -> TokenStream {
        match metadata.flavor {
            MethodFlavor::Plain | MethodFlavor::StreamNext => quote! {
                #[cfg_attr(feature = "bindings-napi", napi)]
            },
            MethodFlavor::Constructor => quote! {
                #[cfg_attr(feature = "bindings-napi", napi(constructor))]
            },
            MethodFlavor::Getter => quote! {
                #[cfg_attr(feature = "bindings-napi", napi(getter))]
            },
            MethodFlavor::Setter => quote! {
                #[cfg_attr(feature = "bindings-napi", napi(setter))]
            },
            MethodFlavor::Factory | MethodFlavor::FactoryWithCallback => quote! {},
        }
    }

    fn method_companions(
        context: &ImplementationContext,
        metadata: &MethodMetadata,
    ) -> TokenStream {
        match metadata.flavor {
            MethodFlavor::Factory => factory_expansion(&context.self_type, metadata),
            MethodFlavor::FactoryWithCallback => factory_with_callback_expansion(&context.self_type, metadata),
            MethodFlavor::StreamNext => stream_next_generator(&context.self_type, &metadata.method),
            _ => quote! {},
        }
    }

    fn error_attributes(context: &ErrorContext) -> TokenStream {
        match context.shape {
            ErrorShape::Unit => quote! {
                #[cfg_attr(feature = "bindings-napi", napi_derive::napi(string_enum))]
            },
            ErrorShape::Data => quote! {
                #[cfg_attr(feature = "bindings-napi", napi_derive::napi)]
            },
        }
    }

    fn error_companions(context: &ErrorContext) -> TokenStream {
        let type_name = &context.item.ident;
        let value_implementations = match context.shape {
            ErrorShape::Unit => quote! {},
            ErrorShape::Data => struct_value_implementations(type_name),
        };
        let error_implementation_block = error_implementations(type_name);
        quote! {
            #value_implementations
            #error_implementation_block
        }
    }
}

/// napi-rs declares an `Option` field of a class as `name?: T`, but its getter returns `null` for
/// `None`, so the public `Option` fields declare `T | null` as their type.
fn declare_nullable_fields(item: &mut syn::ItemStruct) {
    let type_name = item.ident.to_string();
    for field in item.fields.iter_mut() {
        if !matches!(field.vis, syn::Visibility::Public(_)) {
            continue;
        }
        let Some(ts_type) = option_inner(&field.ty).map(|inner| optional_class_field_type(inner, &type_name)) else {
            continue;
        };
        field.attrs.push(syn::parse_quote! { #[cfg_attr(feature = "bindings-napi", napi(ts_type = #ts_type))] });
    }
}

fn struct_value_implementations(type_name: &Ident) -> TokenStream {
    quote! {
        #[cfg(feature = "bindings-napi")]
        const _: () = {
            use napi::bindgen_prelude::ToNapiValue;
            use napi::sys::{napi_env, napi_value};

            impl ToNapiValue for &#type_name {
                unsafe fn to_napi_value(env: napi_env, value: Self) -> napi::Result<napi_value> {
                    let owned: #type_name = ::core::clone::Clone::clone(value);
                    <#type_name as ToNapiValue>::to_napi_value(env, owned)
                }
            }

            impl ToNapiValue for &mut #type_name {
                unsafe fn to_napi_value(env: napi_env, value: Self) -> napi::Result<napi_value> {
                    let owned: #type_name = ::core::clone::Clone::clone(value);
                    <#type_name as ToNapiValue>::to_napi_value(env, owned)
                }
            }
        };
    }
}

fn class_value_implementations(type_name: &Ident) -> TokenStream {
    quote! {
        #[cfg(feature = "bindings-napi")]
        const _: () = {
            use napi::bindgen_prelude::{ClassInstance, FromNapiValue, ToNapiValue};
            use napi::sys::{napi_env, napi_value};

            impl ToNapiValue for &#type_name {
                unsafe fn to_napi_value(env: napi_env, value: Self) -> napi::Result<napi_value> {
                    let owned: #type_name = ::core::clone::Clone::clone(value);
                    <#type_name as ToNapiValue>::to_napi_value(env, owned)
                }
            }

            impl ToNapiValue for &mut #type_name {
                unsafe fn to_napi_value(env: napi_env, value: Self) -> napi::Result<napi_value> {
                    let owned: #type_name = ::core::clone::Clone::clone(value);
                    <#type_name as ToNapiValue>::to_napi_value(env, owned)
                }
            }

            impl FromNapiValue for #type_name {
                unsafe fn from_napi_value(env: napi_env, value: napi_value) -> napi::Result<Self> {
                    let instance = ClassInstance::<#type_name>::from_napi_value(env, value)?;
                    Ok(::core::clone::Clone::clone(instance.as_ref()))
                }
            }
        };
    }
}

fn enum_variant_classes(
    enum_ident: &Ident,
    variants: &Punctuated<Variant, Token![,]>,
) -> TokenStream {
    let union_alias_ident = format_ident!("{}Napi", enum_ident);
    let variant_count = variants.len();
    let either_type_ident: Option<Ident> = match variant_count {
        1 => None,
        2 => Some(format_ident!("Either")),
        n if (3..=26).contains(&n) => Some(format_ident!("Either{n}")),
        n => {
            return syn::Error::new_spanned(
                enum_ident,
                format!("Bindings::export(Enumeration) supports up to 26 data variants (found {n})"),
            )
            .to_compile_error();
        },
    };
    let either_variant_labels: Vec<Ident> =
        (0..variant_count).map(|index| format_ident!("{}", (b'A' + index as u8) as char)).collect();

    let mut variant_class_items = Vec::new();
    let mut from_variant_implementations = Vec::new();
    let mut to_napi_match_arms = Vec::new();
    let mut from_napi_try_branches = Vec::new();
    let mut union_type_params = Vec::new();
    let mut enum_to_union_arms = Vec::new();
    let mut union_to_enum_arms = Vec::new();

    for (variant_index, variant) in variants.iter().enumerate() {
        let variant_ident = &variant.ident;
        let variant_class_ident = format_ident!("{}{}", enum_ident, variant_ident);
        let either_label = &either_variant_labels[variant_index];
        union_type_params.push(quote! { #variant_class_ident });
        let named_fields = match &variant.fields {
            syn::Fields::Named(named) => &named.named,
            _ => unreachable!("non-named variants must be rejected before reaching this function"),
        };
        let field_declarations: Vec<TokenStream> = named_fields
            .iter()
            .map(|field| {
                let field_ident = field.ident.as_ref().expect("named field");
                let field_type = &field.ty;
                if is_byte_vector(field_type) {
                    return quote! { #[napi(ts_type = "Uint8Array")] pub #field_ident: ::bindings_types::napi::Bytes };
                }
                // As for class structures, see `declare_nullable_fields`.
                let ts_type = option_inner(field_type).map(|inner| {
                    let ts_type = optional_class_field_type(inner, &variant_class_ident.to_string());
                    quote! { #[napi(ts_type = #ts_type)] }
                });
                quote! { #ts_type pub #field_ident: #field_type }
            })
            .collect();
        let field_idents: Vec<&Ident> =
            named_fields.iter().map(|field| field.ident.as_ref().expect("named field")).collect();
        let class_field_initializers: Vec<TokenStream> = named_fields
            .iter()
            .map(|field| class_field_initializer(field.ident.as_ref().expect("named field"), &field.ty))
            .collect();
        let class_field_into_variant: Vec<TokenStream> = named_fields
            .iter()
            .map(|field| {
                let field_ident = field.ident.as_ref().expect("named field");
                variant_field_value(&field.ty, quote! { value.#field_ident })
            })
            .collect();
        let class_field_clones_into_variant: Vec<TokenStream> = named_fields
            .iter()
            .map(|field| {
                let field_ident = field.ident.as_ref().expect("named field");
                variant_field_value(&field.ty, quote! { ::core::clone::Clone::clone(&inner.#field_ident) })
            })
            .collect();

        let variant_class_value_implementations = class_value_implementations(&variant_class_ident);
        variant_class_items.push(quote! {
            #[cfg(feature = "bindings-napi")]
            #[napi_derive::napi(constructor)]
            #[derive(Clone)]
            pub struct #variant_class_ident {
                #( #field_declarations ),*
            }

            #variant_class_value_implementations
        });

        from_variant_implementations.push(quote! {
            #[cfg(feature = "bindings-napi")]
            impl From<#variant_class_ident> for #enum_ident {
                fn from(value: #variant_class_ident) -> Self {
                    #enum_ident::#variant_ident {
                        #( #field_idents: #class_field_into_variant ),*
                    }
                }
            }
        });

        to_napi_match_arms.push(quote! {
            #enum_ident::#variant_ident { #( #field_idents ),* } => {
                ToNapiValue::to_napi_value(
                    env,
                    #variant_class_ident { #( #class_field_initializers ),* },
                )
            }
        });

        from_napi_try_branches.push(quote! {
            if <&#variant_class_ident as napi::bindgen_prelude::ValidateNapiValue>::validate(env, val).is_ok() {
                let instance = ClassInstance::<#variant_class_ident>::from_napi_value(env, val)?;
                let inner: &#variant_class_ident =
                    <ClassInstance<#variant_class_ident> as ::core::ops::Deref>::deref(&instance);
                return Ok(#enum_ident::#variant_ident {
                    #( #field_idents: #class_field_clones_into_variant ),*
                });
            }
        });

        let wrap_expression = match &either_type_ident {
            Some(either_ident) => quote! {
                napi::bindgen_prelude::#either_ident::#either_label(
                    #variant_class_ident { #( #class_field_initializers ),* },
                )
            },
            None => quote! {
                #variant_class_ident { #( #class_field_initializers ),* }
            },
        };
        enum_to_union_arms.push(quote! {
            #enum_ident::#variant_ident { #( #field_idents ),* } => { #wrap_expression }
        });

        let unwrap_pattern = match &either_type_ident {
            Some(either_ident) => quote! {
                napi::bindgen_prelude::#either_ident::#either_label(inner)
            },
            None => quote! { inner },
        };
        union_to_enum_arms.push(quote! {
            #unwrap_pattern => { #enum_ident::from(inner) }
        });
    }

    let expected_message = format!("Expected instance of variant class for {}", enum_ident);

    let union_js_name = enum_ident.to_string();
    let union_alias_definition = match &either_type_ident {
        Some(either_ident) => quote! {
            #[cfg(feature = "bindings-napi")]
            #[napi_derive::napi(js_name = #union_js_name)]
            pub type #union_alias_ident =
                napi::bindgen_prelude::#either_ident<#( #union_type_params ),*>;
        },
        None => {
            let single_variant_class = &union_type_params[0];
            quote! {
                #[cfg(feature = "bindings-napi")]
                #[napi_derive::napi(js_name = #union_js_name)]
                pub type #union_alias_ident = #single_variant_class;
            }
        },
    };

    let union_from_implementations = if either_type_ident.is_some() {
        quote! {
            #[cfg(feature = "bindings-napi")]
            impl From<#enum_ident> for #union_alias_ident {
                fn from(value: #enum_ident) -> Self {
                    match value {
                        #( #enum_to_union_arms ),*
                    }
                }
            }

            #[cfg(feature = "bindings-napi")]
            impl From<#union_alias_ident> for #enum_ident {
                fn from(value: #union_alias_ident) -> Self {
                    match value {
                        #( #union_to_enum_arms ),*
                    }
                }
            }
        }
    } else {
        quote! {}
    };

    quote! {
        #( #variant_class_items )*
        #( #from_variant_implementations )*

        #union_alias_definition
        #union_from_implementations

        #[cfg(feature = "bindings-napi")]
        const _: () = {
            use napi::bindgen_prelude::{ClassInstance, FromNapiValue, ToNapiValue};
            use napi::sys::{napi_env, napi_value};

            impl FromNapiValue for #enum_ident {
                unsafe fn from_napi_value(
                    env: napi_env,
                    val: napi_value,
                ) -> napi::Result<Self> {
                    #( #from_napi_try_branches )*
                    Err(napi::Error::from_reason(#expected_message))
                }
            }

            impl ToNapiValue for #enum_ident {
                unsafe fn to_napi_value(
                    env: napi_env,
                    val: Self,
                ) -> napi::Result<napi_value> {
                    match val {
                        #( #to_napi_match_arms ),*
                    }
                }
            }

            impl ToNapiValue for &#enum_ident {
                unsafe fn to_napi_value(
                    env: napi_env,
                    val: Self,
                ) -> napi::Result<napi_value> {
                    let owned: #enum_ident = ::core::clone::Clone::clone(val);
                    <#enum_ident as ToNapiValue>::to_napi_value(env, owned)
                }
            }

            impl ToNapiValue for &mut #enum_ident {
                unsafe fn to_napi_value(
                    env: napi_env,
                    val: Self,
                ) -> napi::Result<napi_value> {
                    let owned: #enum_ident = ::core::clone::Clone::clone(val);
                    <#enum_ident as ToNapiValue>::to_napi_value(env, owned)
                }
            }
        };
    }
}

/// The initializer of a variant class field from the variant's field bound to `field_ident`.
fn class_field_initializer(
    field_ident: &Ident,
    field_type: &syn::Type,
) -> TokenStream {
    if is_byte_vector(field_type) {
        quote! { #field_ident: ::bindings_types::napi::Bytes(#field_ident) }
    } else {
        quote! { #field_ident }
    }
}

/// The value of a variant field made from the variant class's field `value`.
fn variant_field_value(
    field_type: &syn::Type,
    value: TokenStream,
) -> TokenStream {
    if is_byte_vector(field_type) {
        quote! { (#value).0 }
    } else {
        value
    }
}

fn factory_expansion(
    self_type: &syn::Type,
    metadata: &MethodMetadata,
) -> TokenStream {
    let method = &metadata.method;
    let method_ident = &method.sig.ident;
    let method_name = method_ident.to_string();
    let wrapper_ident = format_ident!("{}_bindings_napi", method_ident);
    let inputs = &method.sig.inputs;
    let output = &method.sig.output;
    let asyncness = &method.sig.asyncness;
    let arg_idents = metadata.arg_idents();
    let forward_await = asyncness.as_ref().map(|_| quote! { .await });

    quote! {
        #[cfg(feature = "bindings-napi")]
        #[napi_derive::napi]
        impl #self_type {
            #[napi(js_name = #method_name)]
            pub #asyncness fn #wrapper_ident( #inputs ) #output {
                <#self_type>::#method_ident( #( #arg_idents ),* )#forward_await
            }
        }
    }
}

fn factory_with_callback_expansion(
    self_type: &syn::Type,
    metadata: &MethodMetadata,
) -> TokenStream {
    let method = &metadata.method;
    let method_ident = &method.sig.ident;
    let body = &method.block;
    let callback_inputs = match metadata.callback_inputs() {
        Some(inputs) => inputs,
        None => {
            return syn::Error::new_spanned(
                &method.sig,
                "Bindings::export(Method(FactoryWithCallback)) requires a parameter of type \
                 `Box<dyn Fn(..) + Send + Sync>` (return type must be `()`)",
            )
            .to_compile_error();
        },
    };
    let synthetic_idents: Vec<Ident> = (0..callback_inputs.len()).map(|index| format_ident!("arg{index}")).collect();
    let napi_args_type = napi_args_tuple(&callback_inputs);
    let napi_call_value = napi_call_tuple(&synthetic_idents);

    quote! {
        #[cfg(feature = "bindings-napi")]
        #[napi_derive::napi]
        impl #self_type {
            #[napi(factory)]
            pub fn #method_ident(
                callback: napi::bindgen_prelude::Function<'static, #napi_args_type, ()>,
            ) -> napi::Result<Self> {
                let threadsafe_function = callback
                    .build_threadsafe_function()
                    .callee_handled::<false>()
                    .weak::<true>()
                    .build()
                    .map_err(|error| napi::Error::from_reason(error.to_string()))?;
                let callback: Box<dyn Fn( #( #callback_inputs ),* ) + Send + Sync> =
                    Box::new(move | #( #synthetic_idents: #callback_inputs ),* | {
                        let _ = threadsafe_function.call(
                            #napi_call_value,
                            napi::threadsafe_function::ThreadsafeFunctionCallMode::NonBlocking,
                        );
                    });
                Ok(#body)
            }
        }
    }
}

fn napi_args_tuple(inputs: &[syn::Type]) -> TokenStream {
    match inputs.len() {
        0 => quote! { () },
        1 => {
            let single = &inputs[0];
            quote! { #single }
        },
        _ => quote! { ( #( #inputs ),* ) },
    }
}

fn napi_call_tuple(idents: &[Ident]) -> TokenStream {
    match idents.len() {
        0 => quote! { () },
        1 => {
            let single = &idents[0];
            quote! { #single }
        },
        _ => quote! { ( #( #idents ),* ) },
    }
}

fn stream_next_generator(
    self_type: &syn::Type,
    method: &syn::ImplItemFn,
) -> TokenStream {
    let method_ident = &method.sig.ident;
    let yield_type = match extract_option_inner_type(&method.sig.output) {
        Some(ty) => ty,
        None => {
            return syn::Error::new_spanned(
                &method.sig,
                "Bindings::export(Method(StreamNext)) requires return type `Option<T>`",
            )
            .to_compile_error();
        },
    };

    quote! {
        #[cfg(feature = "bindings-napi")]
        #[napi_derive::napi]
        impl napi::bindgen_prelude::AsyncGenerator for #self_type {
            type Yield = #yield_type;
            type Next = ();
            type Return = ();

            fn next(
                &mut self,
                _value: Option<Self::Next>,
            ) -> impl ::core::future::Future<Output = napi::Result<Option<Self::Yield>>>
                + Send
                + 'static {
                let this: Self = ::core::clone::Clone::clone(self);
                async move { Ok(this.#method_ident().await) }
            }
        }
    }
}

fn extract_option_inner_type(output: &syn::ReturnType) -> Option<syn::Type> {
    let return_type = match output {
        syn::ReturnType::Type(_, return_type) => return_type.as_ref(),
        syn::ReturnType::Default => return None,
    };
    let type_path = match return_type {
        syn::Type::Path(type_path) => type_path,
        _ => return None,
    };
    let last_segment = type_path.path.segments.last()?;
    if last_segment.ident != "Option" {
        return None;
    }
    let generic_arguments = match &last_segment.arguments {
        syn::PathArguments::AngleBracketed(angle_bracketed) => &angle_bracketed.args,
        _ => return None,
    };
    for argument in generic_arguments {
        if let syn::GenericArgument::Type(inner_type) = argument {
            return Some(inner_type.clone());
        }
    }
    None
}

fn error_implementations(type_name: &Ident) -> TokenStream {
    quote! {
        #[cfg(feature = "bindings-napi")]
        impl From<#type_name> for napi::Error {
            fn from(error: #type_name) -> Self {
                napi::Error::from_reason(error.to_string())
            }
        }

        #[cfg(feature = "bindings-napi")]
        impl From<#type_name> for napi::JsError {
            fn from(error: #type_name) -> Self {
                let napi_error: napi::Error = error.into();
                napi::JsError::from(napi_error)
            }
        }
    }
}
