use proc_macro2::TokenStream;
use quote::quote;
use syn::Ident;

use super::super::ast::MetalKernelInfo;

pub struct TraitWiring {
    pub trait_implementation_for: TokenStream,
    pub method_visibility: TokenStream,
}

pub fn build(
    kernel: &MetalKernelInfo,
    trait_name: &Ident,
) -> TraitWiring {
    if kernel.public {
        TraitWiring {
            trait_implementation_for: quote! { crate::backends::common::kernel::#trait_name<crate::backends::metal::Metal> for },
            method_visibility: quote! {},
        }
    } else {
        TraitWiring {
            trait_implementation_for: quote! {},
            method_visibility: quote! { pub(crate) },
        }
    }
}
