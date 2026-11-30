use ::napi::{
    Result, ValueType,
    bindgen_prelude::{FromNapiValue, ToNapiValue, TypeName, Uint8Array, ValidateNapiValue},
    sys::{napi_env, napi_value},
};

/// A `Vec<u8>` field of a napi class, passed to JavaScript as a `Uint8Array`.
/// napi-rs passes a `Vec<u8>` as an `Array` of numbers, and its `Uint8Array` is not `Clone`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Bytes(pub Vec<u8>);

impl From<Vec<u8>> for Bytes {
    fn from(bytes: Vec<u8>) -> Self {
        Self(bytes)
    }
}

impl From<Bytes> for Vec<u8> {
    fn from(bytes: Bytes) -> Self {
        bytes.0
    }
}

impl TypeName for Bytes {
    fn type_name() -> &'static str {
        Uint8Array::type_name()
    }

    fn value_type() -> ValueType {
        Uint8Array::value_type()
    }
}

impl ValidateNapiValue for Bytes {
    unsafe fn validate(
        env: napi_env,
        value: napi_value,
    ) -> Result<napi_value> {
        unsafe { Uint8Array::validate(env, value) }
    }
}

impl FromNapiValue for Bytes {
    unsafe fn from_napi_value(
        env: napi_env,
        value: napi_value,
    ) -> Result<Self> {
        let array = unsafe { Uint8Array::from_napi_value(env, value) }?;
        Ok(Self(array.as_ref().to_vec()))
    }
}

impl ToNapiValue for Bytes {
    unsafe fn to_napi_value(
        env: napi_env,
        value: Self,
    ) -> Result<napi_value> {
        unsafe { Uint8Array::to_napi_value(env, Uint8Array::new(value.0)) }
    }
}

impl ToNapiValue for &Bytes {
    unsafe fn to_napi_value(
        env: napi_env,
        value: Self,
    ) -> Result<napi_value> {
        unsafe { Bytes::to_napi_value(env, value.clone()) }
    }
}

impl ToNapiValue for &mut Bytes {
    unsafe fn to_napi_value(
        env: napi_env,
        value: Self,
    ) -> Result<napi_value> {
        unsafe { Bytes::to_napi_value(env, value.clone()) }
    }
}
