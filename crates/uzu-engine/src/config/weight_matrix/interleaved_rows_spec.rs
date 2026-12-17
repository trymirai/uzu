use uzu_engine_macros::uzu_config;

use crate::{config::weight_matrix::AnyWeightMatrixSpec, data_type::DataType};

#[uzu_config(super::WeightMatrixSpec)]
pub struct InterleavedRowsSpec {
    pub quantization_spec: Option<Box<AnyWeightMatrixSpec>>,
    pub float_dtype: FloatDType,
}

#[derive(Copy, Eq)]
#[uzu_config]
#[serde(rename_all = "lowercase")]
pub enum FloatDType {
    Float32,
    Float16,
    Bfloat16,
}

impl From<FloatDType> for DataType {
    fn from(dtype: FloatDType) -> Self {
        match dtype {
            FloatDType::Float32 => DataType::F32,
            FloatDType::Float16 => DataType::F16,
            FloatDType::Bfloat16 => DataType::BF16,
        }
    }
}
